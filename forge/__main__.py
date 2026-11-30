import argparse
import asyncio
import json
import os
import signal
from collections.abc import Sequence
from contextlib import AsyncExitStack
from dataclasses import asdict
from functools import partial
from pathlib import Path
from statistics import mean
from uuid import uuid4

from diskcache import Cache
from dotenv import load_dotenv
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam, ChatCompletionToolUnionParam

from .appworld_adapter import AppWorldEvaluator, AppWorldPool
from .evaluation import TaskResult, async_evaluate_batch
from .failure_memory import FailureMemory, async_classify_failure
from .llm import ModelSettings, async_chat_completion, client_options_from_env
from .optimization import (
    SearchCheckpoint,
    SearchIteration,
    SynthesisContext,
    async_optimize,
    async_optimize_once,
    async_reflect_prompt,
)
from .persistence import atomic_write_json, atomic_write_text
from .prompts import BASELINE_PROMPT
from .tools import tools


def _parse_concurrency(raw: int | None) -> int:
    if raw is not None:
        return raw
    env_raw = os.getenv("FORGE_CONCURRENCY", "").strip()
    if not env_raw:
        return 1
    try:
        value = int(env_raw)
    except ValueError as error:
        raise ValueError("FORGE_CONCURRENCY must be a positive integer") from error
    if value < 1:
        raise ValueError("FORGE_CONCURRENCY must be a positive integer")
    return value


def _parse_tool_choice() -> str:
    choice = os.getenv("FORGE_TOOL_CHOICE", "required").strip().lower()
    if choice not in {"required", "auto", "none"}:
        raise ValueError("FORGE_TOOL_CHOICE must be one of: required, auto, none")
    return choice


async def _run_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    load_dotenv()
    try:
        solver = ModelSettings.from_env("FORGE")
        client_options = client_options_from_env()
        concurrency = _parse_concurrency(args.concurrency)
        tool_choice = _parse_tool_choice()
    except ValueError as error:
        parser.error(str(error))

    if concurrency < 1:
        parser.error("--concurrency must be positive")

    # AppWorld initializes its data paths at import time.
    os.environ.setdefault("APPWORLD_ROOT", str(Path(".cache/appworld").resolve()))
    from appworld import load_task_ids, path_store

    resuming = args.resume is not None
    resume_config: dict = {}
    checkpoint: SearchCheckpoint | None = None
    if resuming:
        run_directory = args.resume.resolve()
        checkpoint_path = run_directory / "checkpoint.json"
        if not run_directory.is_dir() or not checkpoint_path.is_file():
            parser.error(f"Cannot resume: {checkpoint_path} not found")
        checkpoint = SearchCheckpoint.from_dict(json.loads(checkpoint_path.read_text(encoding="utf-8")))
        run_json_path = run_directory / "run.json"
        if run_json_path.is_file():
            resume_config = json.loads(run_json_path.read_text(encoding="utf-8"))
        experiment_name = run_directory.name
    else:
        run_kind = "search" if args.optimize else "iteration" if args.optimize_once else "baseline"
        experiment_name = f"{run_kind}-{uuid4().hex}"
        run_directory = Path(path_store.experiment_outputs).resolve() / experiment_name

    optimizing = args.optimize_once or args.optimize
    split_ids = load_task_ids(args.split)
    limit = args.limit
    if limit is None and not args.optimize:
        limit = 1
    if resuming and not args.task_id and args.limit is None and "train_ids" in resume_config:
        task_ids = list(resume_config["train_ids"])
    else:
        task_ids = args.task_id or split_ids[:limit]
    if not task_ids:
        parser.error(f"AppWorld split {args.split!r} has no tasks")
    if len(task_ids) != len(set(task_ids)):
        parser.error("Task IDs must be unique in one AppWorld run")
    if not resuming:
        invalid_ids = set(task_ids).difference(split_ids)
        if invalid_ids:
            parser.error(f"Task IDs outside split {args.split!r}: {', '.join(sorted(invalid_ids))}")

    if resuming and args.dev_limit is None and checkpoint is not None:
        dev_ids = list(checkpoint.search.dev_ids)
    else:
        dev_ids = load_task_ids("dev")[: args.dev_limit or 3] if optimizing else []
    if optimizing and not dev_ids:
        parser.error("AppWorld split 'dev' has no tasks")

    system_prompt = BASELINE_PROMPT
    if args.prompt_file:
        try:
            system_prompt = args.prompt_file.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as error:
            parser.error(f"Cannot read --prompt-file: {error}")
        if not system_prompt.strip():
            parser.error("--prompt-file must contain a system prompt")
    elif resuming and checkpoint is not None:
        system_prompt = checkpoint.search.candidates[0].prompt

    cache_dir = os.getenv("FORGE_CACHE_DIR", ".cache/llm")
    environment_url = os.getenv("APPWORLD_ENVIRONMENT_URL", "").strip() or None
    remote_docker = os.getenv("APPWORLD_REMOTE_DOCKER", "").strip().lower() in {"1", "true", "yes"}
    if remote_docker and not environment_url:
        parser.error("APPWORLD_REMOTE_DOCKER requires APPWORLD_ENVIRONMENT_URL.")

    max_steps = args.max_steps
    if resuming and args.max_steps == 25 and "max_steps" in resume_config:
        max_steps = int(resume_config["max_steps"])

    llm_semaphore = asyncio.Semaphore(concurrency)

    async with AsyncExitStack() as resources:
        client = await resources.enter_async_context(AsyncOpenAI(**client_options))
        cache = resources.enter_context(Cache(cache_dir))
        appworld_pool = resources.enter_context(
            AppWorldPool(
                max_workers=concurrency,
                environment_url=environment_url,
                remote_docker=remote_docker,
                appworld_root=os.environ["APPWORLD_ROOT"],
            )
        )

        async def next_action(messages: list[ChatCompletionMessageParam]) -> ChatCompletionMessage:
            async with llm_semaphore:
                response = await async_chat_completion(
                    client,
                    cache,
                    messages=messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    **solver.request_options(),
                )
            return response.choices[0].message

        async def run_batch(ids: Sequence[str], prompt: str, stage: str = "") -> list[TaskResult]:
            batch_experiment = f"{experiment_name}/{stage}" if stage else experiment_name
            batch_dir = run_directory / stage
            if stage and batch_dir.exists():
                aborted = batch_dir.with_name(f"{batch_dir.name}.aborted-{uuid4().hex[:6]}")
                batch_dir.replace(aborted)
            batch_dir.mkdir(parents=True)
            batch_split = stage.rsplit("-", 1)[-1] if stage else args.split
            run_config = {
                "split": batch_split,
                "task_ids": list(ids),
                "system_prompt": prompt,
                **asdict(solver),
                "max_steps": max_steps,
                "concurrency": concurrency,
            }
            atomic_write_json(batch_dir / "run.json", run_config)
            print(f"Run directory: {batch_dir} | {batch_split}: {len(ids)} task(s)", flush=True)
            seen_tasks: set[str] = set()
            task_position = 0

            def open_task(task_id: str):
                nonlocal task_position
                task_position += 1
                task_experiment = batch_experiment
                if task_id in seen_tasks:
                    task_experiment = f"{batch_experiment}/repeats/{task_position:04d}"
                seen_tasks.add(task_id)
                return appworld_pool.open(task_id, experiment_name=task_experiment)

            results_path = batch_dir / "results.jsonl"
            with results_path.open("x", encoding="utf-8") as results_file:
                def record_result(result: TaskResult) -> None:
                    results_file.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
                    results_file.flush()
                    evaluation = result.evaluation
                    print(
                        f"{result.task_id}: score={evaluation.score:.3f} "
                        f"({evaluation.feedback['pass_count']}/{evaluation.feedback['num_tests']} tests) | "
                        f"success={evaluation.success} | {result.stop_reason} "
                        f"after {result.steps}/{max_steps} turn(s)",
                        flush=True,
                    )

                results = await async_evaluate_batch(
                    ids,
                    prompt,
                    open_task=open_task,
                    next_action=next_action,
                    evaluator=AppWorldEvaluator(),
                    max_steps=max_steps,
                    on_result=record_result,
                    trace_dir=batch_dir / "traces",
                    concurrency=concurrency,
                )
            print(f"Mean score: {mean(result.evaluation.score for result in results):.3f}")
            print(f"Results: {results_path}", flush=True)
            return results

        print(f"Solver settings: {solver.request_options()} | concurrency={concurrency}", flush=True)
        if not optimizing:
            await run_batch(task_ids, system_prompt)
            return

        try:
            optimizer = ModelSettings.from_env("FORGE_OPTIMIZER", fallback_model=solver.model)
        except ValueError as error:
            parser.error(str(error))
        optimizer_client = client
        optimizer_url = os.getenv("FORGE_OPTIMIZER_BASE_URL", "").strip()
        optimizer_key = os.getenv("FORGE_OPTIMIZER_API_KEY", "").strip()
        separate_url = optimizer_url and optimizer_url.rstrip("/") != str(client.base_url).rstrip("/")
        if separate_url and not optimizer_key:
            parser.error("Set FORGE_OPTIMIZER_API_KEY when using a separate FORGE_OPTIMIZER_BASE_URL.")
        if optimizer_key:
            optimizer_client = await resources.enter_async_context(
                AsyncOpenAI(base_url=optimizer_url or client.base_url, api_key=optimizer_key, **client_options)
            )
        models_config = {
            **asdict(solver),
            **{f"optimizer_{key}": value for key, value in asdict(optimizer).items()},
        }

        async def optimizer_action(messages: list[ChatCompletionMessageParam]) -> ChatCompletionMessage:
            async with llm_semaphore:
                response = await async_chat_completion(
                    optimizer_client, cache, messages=messages, **optimizer.request_options(),
                )
            return response.choices[0].message

        async def propose(prompt: str, failures: list[TaskResult]) -> str | None:
            print(f"Reflecting on {len(failures)} failed train run(s)", flush=True)
            return await async_reflect_prompt(prompt, failures, next_action=optimizer_action)

        run_directory.mkdir(parents=True, exist_ok=True)
        memory_path = run_directory / "failure_memory.json"
        if resuming and memory_path.is_file():
            memory = FailureMemory.load(memory_path)
        else:
            memory = FailureMemory()
            memory.save(memory_path)

        async def record_failure(parent_id: int, run: TaskResult) -> None:
            cluster_name = await memory.async_observe(
                parent_id, run, classify=partial(async_classify_failure, next_action=optimizer_action),
            )
            if cluster_name is None:
                print(f"Failure memory: skipped invalid assignment for {run.task_id}", flush=True)
                return
            memory.save(memory_path)
            print(f"Failure memory: {run.task_id} -> {cluster_name}", flush=True)

        print(f"Optimizer settings: {optimizer.request_options()}", flush=True)
        print(f"Failure memory: {memory_path}", flush=True)
        if args.optimize:
            iterations = args.iterations or resume_config.get("iterations") or 3
            batch_size = args.batch_size or resume_config.get("batch_size") or 3
            seed = args.seed if args.seed is not None else resume_config.get("seed", 0)
            synthesis_patience = (
                args.synthesis_patience
                if args.synthesis_patience is not None
                else resume_config.get("synthesis_patience")
            )
            synthesis_attempts = args.synthesis_attempts or resume_config.get("synthesis_attempts") or 4
            synthesis_events = args.synthesis_events or resume_config.get("synthesis_events") or 4
            synthesis_mode = args.synthesis_mode or resume_config.get("synthesis_mode") or "agentic"
            synthesize_event = None
            summary_path = run_directory / "synthesis.json"

            reports: list[dict] = []
            all_attempts: list[dict] = []
            all_admitted: list[str] = []
            if resuming and summary_path.is_file():
                existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
                reports = list(existing_summary.get("events", []))
                all_attempts = list(existing_summary.get("attempts", []))
                all_admitted = list(existing_summary.get("admitted_task_ids", []))

            if synthesis_patience is not None:
                from .agentic_synthesis import async_synthesize_agentic_tasks
                from .appworld_synthesis import synthesize_pagination_tasks

                async def authoring_action(
                    messages: list[ChatCompletionMessageParam], authoring_tools: list[ChatCompletionToolUnionParam],
                ) -> ChatCompletionMessage:
                    options = {"tools": authoring_tools, "tool_choice": "auto"} if authoring_tools else {}
                    async with llm_semaphore:
                        response = await async_chat_completion(
                            optimizer_client, cache, messages=messages, **optimizer.request_options(), **options,
                        )
                    return response.choices[0].message

                def open_synthesis_task(task_id: str, full_experiment: str):
                    return appworld_pool.open(task_id, experiment_name=full_experiment)

                async def synthesize_event(context: SynthesisContext) -> tuple[str, ...]:
                    event_path = Path("synthesis") / f"event-{context.number:04d}"
                    event_dir = run_directory / event_path
                    if event_dir.exists():
                        aborted = event_dir.with_name(f"{event_dir.name}.aborted-{uuid4().hex[:6]}")
                        event_dir.replace(aborted)
                    event_dir.mkdir(parents=True, exist_ok=True)
                    print(
                        f"Synthesis event {context.number}/{synthesis_events} after iteration {context.after_iteration}",
                        flush=True,
                    )
                    if synthesis_mode == "agentic":
                        task_ids_synthesized = await async_synthesize_agentic_tasks(
                            memory,
                            train_ids=context.train_ids,
                            tasks_dir=Path(path_store.data) / "tasks",
                            run_directory=event_dir,
                            experiment_name=experiment_name,
                            synthesis_experiment=f"{experiment_name}/{event_path.as_posix()}",
                            environment_url=environment_url,
                            remote_docker=remote_docker,
                            next_action=authoring_action,
                            attempts=synthesis_attempts,
                            seed=seed + context.number - 1,
                            open_task=open_synthesis_task,
                            concurrency=concurrency,
                        )
                    else:
                        def sync_optimizer_action(messages: list[ChatCompletionMessageParam]) -> ChatCompletionMessage:
                            raise RuntimeError("Sync action unavailable")

                        # Templates mode uses sync OpenAI; run inside worker thread with sync client.
                        from openai import OpenAI as SyncOpenAI

                        with SyncOpenAI(
                            base_url=optimizer_url or client.base_url,
                            api_key=optimizer_key or os.environ.get("OPENAI_API_KEY", ""),
                            **client_options,
                        ) as sync_opt_client:
                            from .llm import chat_completion

                            def sync_action(messages: list[ChatCompletionMessageParam]) -> ChatCompletionMessage:
                                resp = chat_completion(
                                    sync_opt_client, cache, messages=messages, **optimizer.request_options(),
                                )
                                return resp.choices[0].message

                            task_ids_synthesized = await asyncio.to_thread(
                                synthesize_pagination_tasks,
                                memory,
                                train_ids=context.train_ids,
                                tasks_dir=Path(path_store.data) / "tasks",
                                run_directory=event_dir,
                                experiment_name=experiment_name,
                                synthesis_experiment=f"{experiment_name}/{event_path.as_posix()}",
                                environment_url=environment_url,
                                remote_docker=remote_docker,
                                next_action=sync_action,
                                attempts=synthesis_attempts,
                                seed=seed + context.number - 1,
                                open_task=open_synthesis_task,
                            )

                    report_path = event_dir / "synthesis.json"
                    event_report = json.loads(report_path.read_text(encoding="utf-8"))
                    reports.append({
                        "number": context.number,
                        "after_iteration": context.after_iteration,
                        "memory_epoch": len(memory.epochs) - 1,
                        "status": event_report["status"],
                        "admitted_task_ids": list(task_ids_synthesized),
                        "report": report_path.relative_to(run_directory).as_posix(),
                    })
                    all_attempts.extend({**attempt, "event": context.number} for attempt in event_report["attempts"])
                    all_admitted.extend(task_ids_synthesized)
                    summary = {
                        "mode": synthesis_mode,
                        "status": "complete" if all_attempts else event_report["status"],
                        "attempts": all_attempts,
                        "admitted_task_ids": all_admitted,
                        "events": reports,
                    }
                    atomic_write_json(summary_path, summary)
                    memory.advance_epoch()
                    memory.save(memory_path)
                    return task_ids_synthesized

            config = {
                "train_ids": task_ids,
                "dev_ids": dev_ids,
                **models_config,
                "iterations": iterations,
                "batch_size": batch_size,
                "seed": seed,
                "max_steps": max_steps,
                "concurrency": concurrency,
                "synthesis_patience": synthesis_patience,
                "synthesis_attempts": synthesis_attempts if synthesize_event is not None else None,
                "synthesis_events": synthesis_events if synthesize_event is not None else None,
                "synthesis_mode": synthesis_mode if synthesize_event is not None else None,
            }
            atomic_write_json(run_directory / "run.json", config)

            search_path = run_directory / "search.json"
            checkpoint_path = run_directory / "checkpoint.json"
            selected_prompt_path = run_directory / "selected_prompt.txt"
            latest_checkpoint: SearchCheckpoint | None = checkpoint

            def persist_checkpoint(state: SearchCheckpoint) -> None:
                nonlocal latest_checkpoint
                latest_checkpoint = state
                atomic_write_json(checkpoint_path, state.to_dict())
                atomic_write_json(search_path, asdict(state.search))
                atomic_write_text(selected_prompt_path, state.search.best_candidate.prompt)

            history_mode = "a" if resuming and (run_directory / "iterations.jsonl").is_file() else "x"
            try:
                with (run_directory / "iterations.jsonl").open(history_mode, encoding="utf-8") as history:
                    def record_iteration(iteration: SearchIteration) -> None:
                        history.write(json.dumps(asdict(iteration), ensure_ascii=False) + "\n")
                        history.flush()
                        print(
                            f"Iteration {iteration.number}/{iterations}: {iteration.result.status} | "
                            f"Parent: {iteration.parent_id} | Best dev candidate: {iteration.best_candidate_id}",
                            flush=True,
                        )

                    search = await async_optimize(
                        system_prompt,
                        train_ids=task_ids,
                        dev_ids=dev_ids,
                        evaluate=run_batch,
                        propose=propose,
                        iterations=iterations,
                        batch_size=batch_size,
                        seed=seed,
                        on_failure=record_failure,
                        on_iteration=record_iteration,
                        synthesize_event=synthesize_event,
                        synthesis_patience=synthesis_patience or 15,
                        max_synthesis_events=synthesis_events,
                        checkpoint=checkpoint,
                        on_checkpoint=persist_checkpoint,
                    )
            finally:
                memory.save(memory_path)
                if latest_checkpoint is not None:
                    persist_checkpoint(latest_checkpoint)

            print(
                f"Best candidate: {search.best_candidate_id} | "
                f"Dev score: {search.best_candidate.dev_score:.3f} | Results: {search_path}"
            )
            return

        iteration = await async_optimize_once(
            system_prompt,
            train_ids=task_ids,
            dev_ids=dev_ids,
            evaluate=run_batch,
            propose=propose,
            on_failure=record_failure,
        )
        iteration_path = run_directory / "iteration.json"
        atomic_write_json(iteration_path, {**models_config, **asdict(iteration)})
        selected_prompt = iteration.candidate_prompt if iteration.selected == "candidate" else system_prompt
        assert selected_prompt is not None
        atomic_write_text(run_directory / "selected_prompt.txt", selected_prompt)
        print(f"Iteration: {iteration.status} | Selected: {iteration.selected} | Results: {iteration_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a prompt on AppWorld tasks.")
    parser.add_argument("--split", choices=("train", "dev", "test_normal", "test_challenge"), default="train")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task-id", action="append", help="Task ID in the split (repeat for several tasks)")
    selection.add_argument(
        "--limit", type=int, help="Use the first N tasks (default: all with --optimize, otherwise 1)"
    )
    parser.add_argument("--prompt-file", type=Path, help="System prompt file (defaults to the baseline)")
    parser.add_argument("--max-steps", type=int, default=25, help="Maximum model turns per task (default: 25)")
    parser.add_argument(
        "--concurrency", type=int, help="Parallel tasks / concurrent LLM requests (default: FORGE_CONCURRENCY or 1)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--optimize-once", action="store_true", help="Propose and evaluate one prompt revision")
    mode.add_argument("--optimize", action="store_true", help="Run multi-iteration prompt search")
    parser.add_argument("--iterations", type=int, help="Prompt search iterations (default: 3)")
    parser.add_argument("--batch-size", type=int, help="Training tasks per search step (default: 3)")
    parser.add_argument("--seed", type=int, help="Prompt search sampling seed (default: 0)")
    parser.add_argument("--dev-limit", type=int, help="Number of dev tasks for optimization (default: 3)")
    parser.add_argument(
        "--synthesis-patience", type=int, help="Enable synthesis after N iterations without a dev gain"
    )
    parser.add_argument("--synthesis-attempts", type=int, help="Number of attempts in a synthesis event (default: 4)")
    parser.add_argument("--synthesis-events", type=int, help="Maximum synthesis events per search (default: 4)")
    parser.add_argument("--synthesis-mode", choices=("agentic", "templates"), help="Synthesis backend (default: agentic)")
    parser.add_argument("--resume", type=Path, help="Resume an interrupted --optimize run from its output directory")
    args = parser.parse_args()

    optimizing = args.optimize_once or args.optimize
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.concurrency is not None and args.concurrency < 1:
        parser.error("--concurrency must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.dev_limit is not None and (not optimizing or args.dev_limit < 1):
        parser.error("--dev-limit requires an optimization mode and must be positive")
    if optimizing and args.split != "train":
        parser.error("Optimization uses --split train")
    for option, value in (
        ("--iterations", args.iterations),
        ("--batch-size", args.batch_size),
        ("--synthesis-patience", args.synthesis_patience),
        ("--synthesis-attempts", args.synthesis_attempts),
        ("--synthesis-events", args.synthesis_events),
    ):
        if value is not None and (not args.optimize or value < 1):
            parser.error(f"{option} requires --optimize and must be positive")
    if args.seed is not None and not args.optimize:
        parser.error("--seed requires --optimize")
    if args.resume is not None and not args.optimize:
        parser.error("--resume requires --optimize")
    if args.synthesis_attempts is not None and args.synthesis_patience is None and args.resume is None:
        parser.error("--synthesis-attempts requires --synthesis-patience")
    if args.synthesis_events is not None and args.synthesis_patience is None and args.resume is None:
        parser.error("--synthesis-events requires --synthesis-patience")
    if args.synthesis_mode is not None and args.synthesis_patience is None and args.resume is None:
        parser.error("--synthesis-mode requires --synthesis-patience")

    if hasattr(signal, "SIGTERM"):
        def _handle_sigterm(signum: int, frame: object) -> None:
            raise KeyboardInterrupt(f"Received signal {signum}")

        signal.signal(signal.SIGTERM, _handle_sigterm)

    asyncio.run(_run_cli(args, parser))


if __name__ == "__main__":
    main()
