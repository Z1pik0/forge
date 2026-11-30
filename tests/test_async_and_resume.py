import asyncio
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, MagicMock, patch

from diskcache import Cache
from openai.types.chat import ChatCompletion, ChatCompletionMessage

from forge.authoring_agent import Tool, async_run_authoring_agent
from forge.environment import Environment
from forge.evaluation import Evaluation, Evaluator, TaskResult, async_evaluate_batch
from forge.failure_memory import FailureAssignment, FailureMemory, async_classify_failure
from forge.llm import async_chat_completion, chat_completion, client_options_from_env
from forge.optimization import SearchCheckpoint, async_optimize
from pydantic import BaseModel


class _FakeEnv(Environment):
    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        self.done = False

    @property
    def instruction(self) -> str:
        return f"solve {self.task_id}"

    def execute_tool(self, call) -> str:
        self.done = True
        return "ok"

    def task_completed(self) -> bool:
        return self.done


class _FakeEvaluator(Evaluator[_FakeEnv]):
    def evaluate(self, environment: _FakeEnv) -> Evaluation:
        return Evaluation(score=1.0 if environment.done else 0.0, success=environment.done, feedback={"pass_count": 1, "num_tests": 1, "failures": []})


class _NoArgs(BaseModel):
    pass


class AsyncAndResumeTests(IsolatedAsyncioTestCase):
    async def test_async_chat_completion_shares_diskcache_with_sync(self):
        with TemporaryDirectory() as tmp:
            with Cache(tmp) as cache:
                sync_client = MagicMock()
                sync_client.base_url = "http://127.0.0.1:4000/v1"
                fake_completion = ChatCompletion(
                    id="cmp-1",
                    choices=[{
                        "finish_reason": "stop",
                        "index": 0,
                        "message": {"role": "assistant", "content": "hi"},
                    }],
                    created=1,
                    model="qwen-27b",
                    object="chat.completion",
                )
                sync_client.chat.completions.create.return_value = fake_completion

                sync_resp = chat_completion(sync_client, cache, model="qwen-27b", messages="hello")
                self.assertEqual(sync_resp.choices[0].message.content, "hi")

                async_client = MagicMock()
                async_client.base_url = "http://127.0.0.1:4000/v1"
                async_client.chat.completions.create = AsyncMock()
                async_resp = await async_chat_completion(async_client, cache, model="qwen-27b", messages="hello")
                self.assertEqual(async_resp.choices[0].message.content, "hi")
                async_client.chat.completions.create.assert_not_awaited()

    async def test_async_evaluate_batch_runs_concurrently_and_preserves_order(self):
        active = 0
        max_active = 0

        @contextmanager
        def open_task(task_id: str):
            yield _FakeEnv(task_id)

        async def next_action(messages):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.03)
            active -= 1
            return ChatCompletionMessage(role="assistant", tool_calls=[{
                "id": "call-1",
                "type": "function",
                "function": {"name": "run_code", "arguments": '{"code": "print(1)"}'},
            }])

        with TemporaryDirectory() as tmp:
            results = await async_evaluate_batch(
                ["t1", "t2", "t3", "t4", "t5", "t6"],
                "sys",
                open_task=open_task,
                next_action=next_action,
                evaluator=_FakeEvaluator(),
                max_steps=2,
                trace_dir=Path(tmp) / "traces",
                concurrency=3,
            )

        self.assertEqual([r.task_id for r in results], ["t1", "t2", "t3", "t4", "t5", "t6"])
        self.assertEqual(max_active, 3)
        self.assertTrue(all(r.evaluation.success for r in results))

    async def test_async_optimize_checkpoints_and_resumes_after_crash(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint_path = root / "checkpoint.json"
            memory_path = root / "failure_memory.json"
            trace_file = root / "trace.jsonl"
            trace_file.write_text('{"step": 1, "role": "assistant"}\n', encoding="utf-8")

            async def eval_crash_on_iter2(ids, prompt, stage):
                if stage.startswith("iteration-0002"):
                    raise RuntimeError("Simulated TPU disconnect")
                return [
                    TaskResult(
                        task_id=task_id,
                        instruction=f"do {task_id}",
                        steps=1,
                        stop_reason="submitted",
                        evaluation=Evaluation(
                            score=1.0 if prompt == "better" or stage == "seed-dev" and task_id == "d1" else 0.5,
                            success=prompt == "better",
                            feedback={"pass_count": 1, "num_tests": 2, "failures": []},
                        ),
                        trace_path=str(trace_file),
                    )
                    for task_id in ids
                ]

            memory = FailureMemory()
            checkpoints: list[SearchCheckpoint] = []

            async def on_failure(parent_id, run):
                async def fake_classify(catalogue, obs):
                    return FailureAssignment(None, "api_err", "API error") if not catalogue else FailureAssignment("api_err", None, None)

                await memory.async_observe(parent_id, run, classify=fake_classify)
                memory.save(memory_path)

            async def propose(prompt, failures):
                return "better"

            with self.assertRaises(RuntimeError):
                await async_optimize(
                    "seed",
                    train_ids=["t1", "t2"],
                    dev_ids=["d1", "d2"],
                    evaluate=eval_crash_on_iter2,
                    propose=propose,
                    iterations=3,
                    batch_size=1,
                    seed=0,
                    on_failure=on_failure,
                    on_checkpoint=lambda cp: (
                        checkpoints.append(cp),
                        checkpoint_path.write_text(json.dumps(cp.to_dict()), encoding="utf-8"),
                    ),
                )

            self.assertEqual(len(checkpoints), 2)  # seed-dev + iteration 1
            loaded_cp = SearchCheckpoint.from_dict(json.loads(checkpoint_path.read_text(encoding="utf-8")))
            loaded_mem = FailureMemory.load(memory_path)
            self.assertEqual(len(loaded_cp.search.iterations), 1)
            self.assertEqual(len(loaded_mem.active), 1)

            async def eval_ok(ids, prompt, stage):
                return [
                    TaskResult(
                        task_id=task_id,
                        instruction=f"do {task_id}",
                        steps=1,
                        stop_reason="submitted",
                        evaluation=Evaluation(score=1.0, success=True, feedback={"pass_count": 1, "num_tests": 1, "failures": []}),
                        trace_path=str(trace_file),
                    )
                    for task_id in ids
                ]

            final_search = await async_optimize(
                "seed",
                train_ids=["t1", "t2"],
                dev_ids=["d1", "d2"],
                evaluate=eval_ok,
                propose=propose,
                iterations=3,
                batch_size=1,
                seed=0,
                checkpoint=loaded_cp,
            )
            self.assertEqual([it.number for it in final_search.iterations], [1, 2, 3])
            self.assertEqual(final_search.best_candidate.prompt, "better")

    async def test_async_run_authoring_agent_finishes_via_tool(self):
        model = AsyncMock(side_effect=[
            ChatCompletionMessage(role="assistant", tool_calls=[{
                "id": "c1", "type": "function", "function": {"name": "done", "arguments": "{}"},
            }])
        ])
        result = await async_run_authoring_agent(
            "Prompt", {}, {"done": Tool(_NoArgs, lambda: {"ready": True}, finishes=True)}, model, max_steps=3,
        )
        self.assertEqual(result.status, "finished")
        self.assertEqual(result.decision, {"ready": True})


class ClientConfigTests(TestCase):
    def test_client_options_from_env_reads_timeout_and_retries(self):
        with patch.dict("os.environ", {"FORGE_REQUEST_TIMEOUT": "45.5", "FORGE_MAX_RETRIES": "6"}):
            opts = client_options_from_env()
        self.assertEqual(opts, {"timeout": 45.5, "max_retries": 6})
