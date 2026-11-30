import asyncio
import json
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from contextlib import AbstractAsyncContextManager, AbstractContextManager, AsyncExitStack, ExitStack, asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, TextIO

from .environment import Environment
from .runner import AsyncNextAction, NextAction, async_run_task, run_task


@dataclass
class Evaluation:
    score: float
    success: bool
    feedback: dict[str, Any] = field(default_factory=dict)
    trace_path: str | None = None
    report_path: str | None = None


class Evaluator[Env: Environment](ABC):
    @abstractmethod
    def evaluate(self, environment: Env) -> Evaluation: ...


@dataclass
class TaskResult:
    task_id: str
    instruction: str
    steps: int
    stop_reason: str
    evaluation: Evaluation
    trace_path: str | None = None

    def read_trace(self) -> list[dict[str, Any]]:
        if self.trace_path is None:
            raise ValueError(f"A trace is required for task {self.task_id!r}")
        with Path(self.trace_path).open(encoding="utf-8") as trace_file:
            return [json.loads(line) for line in trace_file]


def _write_trace_message(output: TextIO, step: int, message: dict[str, Any]) -> None:
    output.write(json.dumps({"step": step, **message}, ensure_ascii=False) + "\n")
    output.flush()


def evaluate_batch[Env: Environment](
    task_ids: Iterable[str],
    system_prompt: str,
    *,
    open_task: Callable[[str], AbstractContextManager[Env]],
    next_action: NextAction,
    evaluator: Evaluator[Env],
    max_steps: int = 40,
    on_result: Callable[[TaskResult], None] | None = None,
    trace_dir: Path | None = None,
) -> list[TaskResult]:
    """Run tasks sequentially, evaluating each while its session is still open."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")

    results = []
    for position, task_id in enumerate(task_ids, start=1):
        with open_task(task_id) as environment, ExitStack() as resources:
            trace_path = None
            record_message = None
            if trace_dir is not None:
                trace_path = (trace_dir / f"{position:04d}" / "trace.jsonl").resolve()
                trace_path.parent.mkdir(parents=True, exist_ok=True)
                trace_file = resources.enter_context(trace_path.open("x", encoding="utf-8"))
                record_message = partial(_write_trace_message, trace_file)

            steps, stop_reason = run_task(
                environment,
                next_action,
                system_prompt=system_prompt,
                max_steps=max_steps,
                on_message=record_message,
            )
            result = TaskResult(
                task_id=task_id,
                instruction=environment.instruction,
                steps=steps,
                stop_reason=stop_reason,
                evaluation=evaluator.evaluate(environment),
                trace_path=str(trace_path) if trace_path is not None else None,
            )
        results.append(result)
        if on_result is not None:
            on_result(result)
    return results


@asynccontextmanager
async def _open_async[Env: Environment](
    open_task: Callable[[str], AbstractContextManager[Env] | AbstractAsyncContextManager[Env]],
    task_id: str,
):
    manager = await asyncio.to_thread(open_task, task_id)
    if isinstance(manager, AbstractAsyncContextManager):
        async with manager as environment:
            yield environment
        return
    environment = await asyncio.to_thread(manager.__enter__)
    exc_info: tuple[Any, Any, Any] = (None, None, None)
    try:
        yield environment
    except BaseException:
        exc_info = sys.exc_info()
        raise
    finally:
        await asyncio.to_thread(manager.__exit__, *exc_info)


async def async_evaluate_batch[Env: Environment](
    task_ids: Iterable[str],
    system_prompt: str,
    *,
    open_task: Callable[[str], AbstractContextManager[Env] | AbstractAsyncContextManager[Env]],
    next_action: AsyncNextAction,
    evaluator: Evaluator[Env],
    max_steps: int = 40,
    on_result: Callable[[TaskResult], None] | None = None,
    trace_dir: Path | None = None,
    concurrency: int = 1,
) -> list[TaskResult]:
    """Run tasks up to `concurrency` in parallel while preserving task order."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if concurrency < 1:
        raise ValueError("concurrency must be positive")

    ids = list(task_ids)
    semaphore = asyncio.Semaphore(concurrency)
    ordered_results: list[TaskResult | None] = [None] * len(ids)

    async def run_one(index: int, task_id: str) -> None:
        position = index + 1
        async with semaphore:
            async with _open_async(open_task, task_id) as environment, AsyncExitStack() as resources:
                trace_path = None
                record_message = None
                if trace_dir is not None:
                    trace_path = (trace_dir / f"{position:04d}" / "trace.jsonl").resolve()
                    trace_path.parent.mkdir(parents=True, exist_ok=True)
                    trace_file = resources.enter_context(trace_path.open("x", encoding="utf-8"))
                    record_message = partial(_write_trace_message, trace_file)

                steps, stop_reason = await async_run_task(
                    environment,
                    next_action,
                    system_prompt=system_prompt,
                    max_steps=max_steps,
                    on_message=record_message,
                )
                evaluation = await asyncio.to_thread(evaluator.evaluate, environment)
                result = TaskResult(
                    task_id=task_id,
                    instruction=environment.instruction,
                    steps=steps,
                    stop_reason=stop_reason,
                    evaluation=evaluation,
                    trace_path=str(trace_path) if trace_path is not None else None,
                )
            ordered_results[index] = result
            if on_result is not None:
                on_result(result)

    await asyncio.gather(*(run_one(index, task_id) for index, task_id in enumerate(ids)))
    return [result for result in ordered_results if result is not None]
