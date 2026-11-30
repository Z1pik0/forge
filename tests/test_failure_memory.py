import json
from dataclasses import asdict
from functools import partial
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from openai.types.chat import ChatCompletionMessage

from forge.evaluation import Evaluation, TaskResult
from forge.failure_memory import FailureAssignment, FailureMemory, classify_failure
from forge.optimization import optimize, optimize_once, reflect_prompt, shuffled_batches


def reply(assignment: FailureAssignment) -> ChatCompletionMessage:
    content = f"<assignment>{json.dumps(asdict(assignment))}</assignment>"
    return ChatCompletionMessage(role="assistant", content=content)


class FailureMemoryTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.memory_path = self.root / "failure_memory.json"

    def run_result(self, task, score, stage="train"):
        trace = self.root / stage / f"{task}.jsonl"
        trace.parent.mkdir(parents=True, exist_ok=True)
        events = [
            {"step": 0, "role": "user", "content": f"Find all {task}"},
            {"step": 1, "role": "assistant", "content": f"Read first page of {task}"},
            {"step": 1, "role": "tool", "content": f"More {task} on next page"},
        ]
        trace.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        return TaskResult(task, f"Find all {task}", 1, "submitted",
                          Evaluation(score, score == 1, {"coverage": score}), str(trace))

    def test_optimizer_requests_mask_credentials_from_trace_and_feedback(self):
        run = self.run_result("pages", 0.5)
        path = Path(run.trace_path)
        entries = [
            {"step": 1, "role": "tool", "content": "{'password': 'Example-pass-123'}"},
            {"step": 2, "role": "tool", "content": "owner@example.test eyJabc123.def456.xyz789"},
            {"step": 3, "role": "assistant", "content": "Tried Example-pass-123 on page two."},
        ]
        path.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")
        run.evaluation.feedback["details"] = "Example-pass-123 should never be in model evidence"
        action = Mock(return_value=ChatCompletionMessage(role="assistant", content=""))
        memory = FailureMemory(partial(classify_failure, next_action=action))
        memory.observe(0, run)
        reflect_prompt("seed", [run], next_action=action)
        for call in action.call_args_list:
            content = call.args[0][1]["content"]
            for secret in ("Example-pass-123", "owner@example.test", "eyJabc123.def456.xyz789"):
                self.assertNotIn(secret, content)
            self.assertIn("page two", content)
            self.assertIn("[redacted]", content)
        self.assertIn("Example-pass-123", path.read_text(encoding="utf-8"))

    def test_synthesis_follows_stagnation_and_runs_in_the_next_batch(self):
        stages = {}

        def evaluate(ids, prompt, stage):
            stages[stage] = tuple(ids)
            score = 0.5 if prompt == "seed" else 1.0
            return [self.run_result(task, score, stage) for task in ids]

        propose = Mock(side_effect=["revision", None])
        synthesize = Mock(return_value="new")
        search = optimize(
            "seed", train_ids=["old"], dev_ids=["dev"], evaluate=evaluate,
            propose=propose, iterations=4, batch_size=1, synthesize=synthesize, synthesis_patience=1,
        )
        self.assertEqual(stages["iteration-0002/parent-train"], ("old",))
        self.assertEqual(stages["iteration-0003/parent-train"], ("new",))
        self.assertEqual(search.synthetic_train_ids, ("new",))
        self.assertEqual(search.dev_ids, ("dev",))
        synthesize.assert_called_once_with()

    def test_synthesized_tasks_take_priority_across_train_batches(self):
        synthetic_ids = ("positive", "negative", "boundary", "stress")
        synthesize = Mock(return_value=synthetic_ids)

        def evaluate(ids, prompt, stage):
            return [self.run_result(task, 1.0, stage) for task in ids]

        search = optimize(
            "seed", train_ids=["old"], dev_ids=["dev"], evaluate=evaluate,
            propose=lambda *_: None, iterations=4, batch_size=3,
            synthesize=synthesize, synthesis_patience=1,
        )
        self.assertEqual(search.synthetic_train_ids, synthetic_ids)
        refreshed_order = search.iterations[1].batch_ids + search.iterations[2].batch_ids
        self.assertEqual(set(refreshed_order[:4]), set(synthetic_ids))
        self.assertEqual(refreshed_order[4], "old")
        self.assertEqual(search.dev_ids, ("dev",))
        synthesize.assert_called_once_with()

    def test_synthesis_restarts_patience_after_empty_events_and_uses_expanded_train(self):
        memory = FailureMemory(lambda catalogue, _: (
            FailureAssignment("failure", None, None) if catalogue
            else FailureAssignment(None, "failure", "Failed to get the full list")
        ))
        calls = []

        def synthesize(context):
            tasks = [item.run.task_id for cluster in memory.active for item in cluster.observations]
            calls.append((context, tasks))
            memory.advance_epoch()
            return {1: "first", 2: None, 3: ["second"]}[context.number]

        def evaluate(ids, prompt, stage):
            return [self.run_result(task, 0.5, stage) for task in ids]

        search = optimize(
            "seed", train_ids=["old"], dev_ids=["dev"], evaluate=evaluate,
            propose=lambda *_: None, iterations=9, batch_size=1,
            on_failure=memory.observe, synthesize_event=synthesize,
            synthesis_patience=2, max_synthesis_events=3,
        )
        self.assertEqual([(event.number, event.after_iteration, event.admitted_task_ids)
                          for event in search.synthesis_events], [(1, 2, ("first",)), (2, 4, ()), (3, 6, ("second",))])
        self.assertEqual(calls[0][0].train_ids, ("old",))
        self.assertEqual(calls[1][0].train_ids, ("old", "first"))
        self.assertIn("first", calls[1][1])
        self.assertEqual(search.synthetic_train_ids, ("first", "second"))
        self.assertFalse(any("dev" in observed for _, observed in calls))

    def test_sampler_keeps_unseen_tasks_ahead_of_visited_tasks_across_refreshes(self):
        train_ids = {"a", "b", "c", "d", "e"}
        batches = shuffled_batches(sorted(train_ids), 2, Random(0))
        visited = set(next(batches))
        unseen = train_ids - visited
        batches.refresh_after_synthesis(["new"])
        next_batch = set(next(batches))
        self.assertLessEqual(next_batch, unseen | {"new"})
        self.assertTrue(next_batch & unseen)

        batches.refresh_after_synthesis(["newer"])
        priority = ((unseen | {"new"}) - next_batch) | {"newer"}
        order = [task_id for _ in range(4) for task_id in next(batches)]
        self.assertEqual(set(order[:len(priority)]), priority)
        self.assertEqual(set(order[len(priority):7]), visited | next_batch)
        self.assertIn(order[7], train_ids | {"new", "newer"})

    def test_two_batches_share_support_even_when_second_revision_is_rejected(self):
        action = Mock(side_effect=[
            reply(FailureAssignment(None, "missed_pagination", "Stopped after the first page.")),
            reply(FailureAssignment("missed_pagination", None, None)),
        ])
        memory = FailureMemory(partial(classify_failure, next_action=action))

        def evaluate(ids, prompt, stage):
            scores = {"tracks": 0.5 if prompt == "seed" else 1, "payments": 0,
                      "perfect": 1, "dev": 0 if prompt == "seed" else 0.5}
            return [self.run_result(task, scores[task], stage) for task in ids]

        propose = Mock(side_effect=["revision one", "revision two"])
        search = optimize(
            "seed", train_ids=["tracks", "perfect", "payments"], dev_ids=["dev"],
            evaluate=evaluate, propose=propose, iterations=2, batch_size=2,
            batch_sampler=lambda *_: iter([["tracks", "perfect"], ["payments", "perfect"]]),
            on_failure=memory.observe,
        )
        self.assertEqual([it.result.status for it in search.iterations], ["admitted", "rejected"])
        self.assertEqual([[r.task_id for r in call.args[1]] for call in propose.call_args_list],
                         [["tracks"], ["payments"]])
        self.assertEqual(action.call_count, 2)
        first, second = [call.args[0][1]["content"] for call in action.call_args_list]
        first_catalogue, first_observation = first.split("\n\n## Observation\n")
        self.assertEqual(first_catalogue, "## Active catalogue\n[]")
        self.assertIn('"coverage": 0.5', first_observation)
        self.assertIn('"step": 0', first_observation)
        self.assertLess(first_observation.index("Read first page"), first_observation.index("More tracks"))
        second_catalogue = json.loads(second.split("\n\n", 1)[0].split("\n", 1)[1])
        self.assertEqual(second_catalogue, [memory.active[0].summary()])
        self.assertNotIn("tracks", second)

        memory.save(self.memory_path)
        clusters = json.loads(self.memory_path.read_text("utf-8"))["epochs"][0]["clusters"]
        self.assertEqual([cluster["cluster_name"] for cluster in clusters], ["missed_pagination"])
        support = clusters[0]["observations"]
        self.assertEqual([(r["parent_id"], r["task_id"], r["score"]) for r in support],
                         [(0, "tracks", 0.5), (1, "payments", 0)])
        for observation in support:
            trace = Path(observation["trace_path"])
            self.assertFalse(trace.is_absolute())
            self.assertTrue((self.memory_path.parent / trace).is_file())

    def test_refining_preserves_support_and_epoch_order(self):
        classify = Mock()
        memory = FailureMemory(classify)
        run = self.run_result("artists", 0.5)

        def assign(old, new, description):
            classify.return_value = FailureAssignment(old, new, description)
            return memory.observe(0, run)

        assign(None, "first_page", "First page only")
        assign(None, "wrong_order", "Incorrect sorting")
        assign("first_page", "missed_pages", "Incomplete traversal")
        assign("missed_pages", "missed_pages", "Stopped with more results available")
        self.assertEqual([c.cluster_name for c in memory.active], ["missed_pages", "wrong_order"])
        self.assertEqual(len(memory.active[0].observations), 3)
        memory.save(self.memory_path)
        before = self.memory_path.read_bytes()
        for invalid in [
            ("missed_pages", "wrong_order", "Conflict"), (None, "wrong_order", "Duplicate"),
            ("first_page", None, None), ("unknown", "other", "Missing target"),
            (None, None, None), ("missed_pages", None, "Incomplete refinement"),
            (None, "Bad Name", "Invalid name"), (None, "other", " "),
        ]:
            with self.subTest(invalid=invalid):
                self.assertIsNone(assign(*invalid))
        memory.save(self.memory_path)
        self.assertEqual(self.memory_path.read_bytes(), before)
        memory.advance_epoch()
        self.assertFalse(memory.active)
        self.assertIsNone(assign("missed_pages", None, None))
        assign(None, "missed_pages", "First support in the new epoch")
        memory.save(self.memory_path)
        snapshot = json.loads(self.memory_path.read_text("utf-8"))
        self.assertEqual(snapshot["active_epoch"], 1)
        self.assertEqual(snapshot["epochs"][0], json.loads(before)["epochs"][0])
        self.assertEqual(len(memory.active[0].observations), 1)

    def test_invalid_assignment_still_reaches_batch_reflection(self):
        valid = reply(FailureAssignment(None, "missed_pages", "Incomplete traversal"))
        malformed = ChatCompletionMessage(role="assistant", content="<assignment>{}</assignment>")
        action = Mock(side_effect=[malformed, valid])
        memory = FailureMemory(partial(classify_failure, next_action=action))

        def propose(prompt, failures):
            self.assertEqual([run.task_id for run in failures], ["one", "two"])
            self.assertEqual([o.run.task_id for o in memory.active[0].observations], ["two"])
            return None

        result = optimize_once(
            "seed", train_ids=["one", "two"], dev_ids=["dev"],
            evaluate=lambda ids, prompt, stage: [self.run_result(task, 0, stage) for task in ids],
            propose=propose, on_failure=memory.observe,
        )
        self.assertEqual(result.status, "no_proposal")
        self.assertEqual(action.call_count, 2)

    def test_malformed_classifier_replies_leave_the_catalogue_empty(self):
        run = self.run_result("pages", 0.5)
        action = Mock()
        memory = FailureMemory(partial(classify_failure, next_action=action))
        fields = asdict(FailureAssignment(None, "missed_pages", "Stopped on page one"))
        payload = json.dumps(fields)
        block = f"<assignment>{payload}</assignment>"
        for content in [
            payload, block + block, "<assignment>{</assignment>", "<assignment>[]</assignment>",
            "<assignment>" + json.dumps({**fields, "unexpected": 0}) + "</assignment>",
            "<assignment>" + json.dumps({**fields, "new_failure_description": 42}) + "</assignment>",
            '<assignment>{"cluster_name": "other", ' + payload[1:] + "</assignment>",
        ]:
            with self.subTest(content=content):
                action.return_value = ChatCompletionMessage(role="assistant", content=content)
                self.assertIsNone(memory.observe(0, run))
                self.assertFalse(memory.active)
