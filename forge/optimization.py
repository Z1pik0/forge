import asyncio
import json
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass
from random import Random
from statistics import mean
from typing import Any

from .evaluation import TaskResult
from .evidence import redact_model_evidence
from .prompts import REFLECTION_PROMPT
from .runner import AsyncNextAction, NextAction

type EvaluateStage = Callable[[Sequence[str], str, str], list[TaskResult]]
type AsyncEvaluateStage = Callable[[Sequence[str], str, str], Awaitable[list[TaskResult]]]
type ProposePrompt = Callable[[str, list[TaskResult]], str | None]
type AsyncProposePrompt = Callable[[str, list[TaskResult]], Awaitable[str | None]]
type FailureObserver = Callable[[int, TaskResult], object]
type AsyncFailureObserver = Callable[[int, TaskResult], Awaitable[object]]


@dataclass
class IterationResult:
    parent_train_score: float
    parent_dev_score: float
    status: str
    selected: str = "parent"
    candidate_prompt: str | None = None
    candidate_train_score: float | None = None
    candidate_dev_score: float | None = None


@dataclass(frozen=True)
class Candidate:
    id: int
    prompt: str
    parent_id: int | None
    dev_scores: tuple[float, ...]

    @property
    def dev_score(self) -> float:
        return mean(self.dev_scores)


@dataclass
class SearchIteration:
    number: int
    parent_id: int
    batch_ids: tuple[str, ...]
    admitted_candidate_id: int | None
    best_candidate_id: int
    result: IterationResult


@dataclass(frozen=True)
class SynthesisContext:
    number: int
    after_iteration: int
    train_ids: tuple[str, ...]


@dataclass(frozen=True)
class SynthesisEvent:
    number: int
    after_iteration: int
    admitted_task_ids: tuple[str, ...]


@dataclass
class SearchResult:
    dev_ids: tuple[str, ...]
    candidates: tuple[Candidate, ...]
    iterations: tuple[SearchIteration, ...]
    best_candidate_id: int
    synthetic_train_ids: tuple[str, ...] = ()
    synthesis_events: tuple[SynthesisEvent, ...] = ()

    @property
    def best_candidate(self) -> Candidate:
        return self.candidates[self.best_candidate_id]


@dataclass
class SearchCheckpoint:
    search: SearchResult
    train_ids: tuple[str, ...]
    stalled: int
    sampler_state: dict[str, Any] | None
    rng_state: list[Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dev_ids": list(self.search.dev_ids),
            "candidates": [
                {
                    "id": candidate.id,
                    "prompt": candidate.prompt,
                    "parent_id": candidate.parent_id,
                    "dev_scores": list(candidate.dev_scores),
                }
                for candidate in self.search.candidates
            ],
            "iterations": [
                {
                    "number": iteration.number,
                    "parent_id": iteration.parent_id,
                    "batch_ids": list(iteration.batch_ids),
                    "admitted_candidate_id": iteration.admitted_candidate_id,
                    "best_candidate_id": iteration.best_candidate_id,
                    "result": {
                        "parent_train_score": iteration.result.parent_train_score,
                        "parent_dev_score": iteration.result.parent_dev_score,
                        "status": iteration.result.status,
                        "selected": iteration.result.selected,
                        "candidate_prompt": iteration.result.candidate_prompt,
                        "candidate_train_score": iteration.result.candidate_train_score,
                        "candidate_dev_score": iteration.result.candidate_dev_score,
                    },
                }
                for iteration in self.search.iterations
            ],
            "best_candidate_id": self.search.best_candidate_id,
            "synthetic_train_ids": list(self.search.synthetic_train_ids),
            "synthesis_events": [
                {
                    "number": event.number,
                    "after_iteration": event.after_iteration,
                    "admitted_task_ids": list(event.admitted_task_ids),
                }
                for event in self.search.synthesis_events
            ],
            "train_ids": list(self.train_ids),
            "stalled": self.stalled,
            "sampler_state": self.sampler_state,
            "rng_state": self.rng_state,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SearchCheckpoint":
        candidates = tuple(
            Candidate(
                id=entry["id"],
                prompt=entry["prompt"],
                parent_id=entry["parent_id"],
                dev_scores=tuple(entry["dev_scores"]),
            )
            for entry in payload["candidates"]
        )
        iterations = tuple(
            SearchIteration(
                number=entry["number"],
                parent_id=entry["parent_id"],
                batch_ids=tuple(entry["batch_ids"]),
                admitted_candidate_id=entry["admitted_candidate_id"],
                best_candidate_id=entry["best_candidate_id"],
                result=IterationResult(**entry["result"]),
            )
            for entry in payload["iterations"]
        )
        events = tuple(
            SynthesisEvent(
                number=entry["number"],
                after_iteration=entry["after_iteration"],
                admitted_task_ids=tuple(entry["admitted_task_ids"]),
            )
            for entry in payload.get("synthesis_events", [])
        )
        search = SearchResult(
            dev_ids=tuple(payload["dev_ids"]),
            candidates=candidates,
            iterations=iterations,
            best_candidate_id=payload["best_candidate_id"],
            synthetic_train_ids=tuple(payload.get("synthetic_train_ids", [])),
            synthesis_events=events,
        )
        return cls(
            search=search,
            train_ids=tuple(payload["train_ids"]),
            stalled=payload["stalled"],
            sampler_state=payload.get("sampler_state"),
            rng_state=payload["rng_state"],
        )


type ParentSelector = Callable[[Sequence[Candidate], Random], Candidate]
type BatchSampler = Callable[[Sequence[str], int, Random], Iterator[Sequence[str]]]
type SynthesizedIds = str | Sequence[str] | None


def _reflection_messages(parent_prompt: str, observations: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": REFLECTION_PROMPT},
        {"role": "user", "content": json.dumps(redact_model_evidence({
            "current_system_prompt": parent_prompt,
            "failed_runs": observations,
        }), ensure_ascii=False)},
    ]


def _extract_system_prompt(content: str | None) -> str | None:
    text = content or ""
    start, end = "<system_prompt>", "</system_prompt>"
    if text.count(start) != 1 or text.count(end) != 1:
        return None
    prompt, closing_tag, _ = text.partition(start)[2].partition(end)
    if not closing_tag:
        return None
    return prompt.strip() or None


def _observation_record(failure: TaskResult, trace: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "task_id": failure.task_id,
        "instruction": failure.instruction,
        "score": failure.evaluation.score,
        "stop_reason": failure.stop_reason,
        "feedback": failure.evaluation.feedback,
        "trace": [event for event in trace if event["step"] > 0],
    }


def reflect_prompt(
    parent_prompt: str, failures: list[TaskResult], *, next_action: NextAction
) -> str | None:
    observations = [_observation_record(failure, failure.read_trace()) for failure in failures]
    message = next_action(_reflection_messages(parent_prompt, observations))  # type: ignore[arg-type]
    return _extract_system_prompt(message.content)


async def async_reflect_prompt(
    parent_prompt: str, failures: list[TaskResult], *, next_action: AsyncNextAction
) -> str | None:
    traces = await asyncio.gather(*(asyncio.to_thread(failure.read_trace) for failure in failures))
    observations = [_observation_record(failure, trace) for failure, trace in zip(failures, traces, strict=True)]
    message = await next_action(_reflection_messages(parent_prompt, observations))  # type: ignore[arg-type]
    return _extract_system_prompt(message.content)


def _validate_task_lists(train_ids: Sequence[str], dev_ids: Sequence[str]) -> None:
    if not train_ids or not dev_ids or set(train_ids).intersection(dev_ids):
        raise ValueError("Optimization requires non-empty, disjoint train and dev task lists")


def _evaluate_stage(
    evaluate: EvaluateStage, ids: Sequence[str], prompt: str, stage: str
) -> list[TaskResult]:
    results = evaluate(ids, prompt, stage)
    if tuple(result.task_id for result in results) != tuple(ids):
        raise ValueError(f"{stage} returned results that do not match its task list")
    if any(not 0 <= result.evaluation.score <= 1 for result in results):
        raise ValueError(f"{stage} returned scores outside [0, 1]")
    return results


def _optimize_step(
    parent: Candidate,
    *,
    train_ids: Sequence[str],
    dev_ids: Sequence[str],
    evaluate: EvaluateStage,
    propose: ProposePrompt,
    on_failure: FailureObserver | None,
    stage_prefix: str = "",
) -> tuple[IterationResult, tuple[float, ...] | None]:
    parent_train = _evaluate_stage(evaluate, train_ids, parent.prompt, f"{stage_prefix}parent-train")
    result = IterationResult(
        parent_train_score=mean(run.evaluation.score for run in parent_train),
        parent_dev_score=parent.dev_score,
        status="no_failures",
    )
    failures = [run for run in parent_train if run.evaluation.score < 1]
    if not failures:
        return result, None

    if on_failure is not None:
        for failure in failures:
            on_failure(parent.id, failure)

    proposal = (propose(parent.prompt, failures) or "").strip()
    if not proposal or proposal == parent.prompt.strip():
        result.status = "no_proposal"
        return result, None

    result.candidate_prompt = proposal
    candidate_train = _evaluate_stage(evaluate, train_ids, proposal, f"{stage_prefix}candidate-train")
    result.candidate_train_score = mean(run.evaluation.score for run in candidate_train)
    if result.candidate_train_score <= result.parent_train_score:
        result.status = "rejected"
        return result, None

    candidate_dev = _evaluate_stage(evaluate, dev_ids, proposal, f"{stage_prefix}candidate-dev")
    dev_scores = tuple(run.evaluation.score for run in candidate_dev)
    result.candidate_dev_score = mean(dev_scores)
    result.status = "admitted"
    if result.candidate_dev_score > result.parent_dev_score:
        result.selected = "candidate"
    return result, dev_scores


def optimize_once(
    parent_prompt: str,
    *,
    train_ids: Sequence[str],
    dev_ids: Sequence[str],
    evaluate: EvaluateStage,
    propose: ProposePrompt,
    on_failure: FailureObserver | None = None,
) -> IterationResult:
    """Screen one revision on train, then select on the fixed dev tasks."""
    train_ids, dev_ids = tuple(train_ids), tuple(dev_ids)
    _validate_task_lists(train_ids, dev_ids)
    parent_dev = _evaluate_stage(evaluate, dev_ids, parent_prompt, "parent-dev")
    parent = Candidate(0, parent_prompt, None, tuple(run.evaluation.score for run in parent_dev))
    result, _ = _optimize_step(
        parent,
        train_ids=train_ids,
        dev_ids=dev_ids,
        evaluate=evaluate,
        propose=propose,
        on_failure=on_failure,
    )
    return result


def select_parent(candidates: Sequence[Candidate], rng: Random) -> Candidate:
    """Sample an undominated candidate in proportion to its per-task dev wins."""
    best_scores = [
        max(scores) for scores in zip(*(candidate.dev_scores for candidate in candidates), strict=True)
    ]
    undominated = []
    for candidate in candidates:
        dominated = any(
            other.dev_scores != candidate.dev_scores
            and all(a >= b for a, b in zip(other.dev_scores, candidate.dev_scores, strict=True))
            for other in candidates
        )
        if not dominated:
            undominated.append(candidate)

    front = []
    for task_index, best_score in enumerate(best_scores):
        front.extend(candidate for candidate in undominated if candidate.dev_scores[task_index] == best_score)
    return rng.choice(front)


class ShuffledBatches(Iterator[tuple[str, ...]]):
    """Track minibatch position and which tasks were seen in the sampling epoch."""

    def __init__(self, train_ids: Sequence[str], batch_size: int, rng: Random) -> None:
        if not train_ids or batch_size < 1:
            raise ValueError("Batches require training tasks and a positive batch size")
        self.train_ids = tuple(train_ids)
        self.batch_size = batch_size
        self.rng = rng
        self.order: list[str] = []
        self.offset = 0
        self.seen: set[str] = set()

    def _set_order(self, order: list[str]) -> None:
        padding = -len(order) % self.batch_size
        self.order = order + self.rng.choices(self.train_ids, k=padding)
        self.offset = 0

    def __next__(self) -> tuple[str, ...]:
        if self.offset == len(self.order):
            order = list(self.train_ids)
            self.rng.shuffle(order)
            self._set_order(order)
            self.seen.clear()
        batch = tuple(self.order[self.offset : self.offset + self.batch_size])
        self.offset += self.batch_size
        self.seen.update(batch)
        return batch

    def state(self) -> dict[str, Any]:
        return {
            "order": list(self.order),
            "offset": self.offset,
            "seen": sorted(self.seen),
        }

    def restore(self, state: dict[str, Any] | None) -> None:
        if not state:
            return
        self.order = list(state.get("order", []))
        self.offset = int(state.get("offset", 0))
        self.seen = set(state.get("seen", []))

    def refresh_after_synthesis(self, new_ids: Sequence[str]) -> None:
        if not new_ids:
            return
        order = list(dict.fromkeys(self.order or self.train_ids))
        priority = [task_id for task_id in order if task_id not in self.seen]
        priority.extend(new_ids)
        visited = [task_id for task_id in order if task_id in self.seen]
        self.rng.shuffle(priority)
        self.rng.shuffle(visited)
        self.train_ids = (*self.train_ids, *new_ids)
        self._set_order(priority + visited)


def shuffled_batches(train_ids: Sequence[str], batch_size: int, rng: Random) -> ShuffledBatches:
    return ShuffledBatches(train_ids, batch_size, rng)


def optimize(
    seed_prompt: str,
    *,
    train_ids: Sequence[str],
    dev_ids: Sequence[str],
    evaluate: EvaluateStage,
    propose: ProposePrompt,
    iterations: int,
    batch_size: int,
    seed: int = 0,
    parent_selector: ParentSelector = select_parent,
    batch_sampler: BatchSampler = shuffled_batches,
    on_failure: FailureObserver | None = None,
    on_iteration: Callable[[SearchIteration], None] | None = None,
    synthesize: Callable[[], SynthesizedIds] | None = None,
    synthesize_event: Callable[[SynthesisContext], SynthesizedIds] | None = None,
    synthesis_patience: int = 15,
    max_synthesis_events: int = 1,
) -> SearchResult:
    """Run prompt search on fixed dev data with optional task synthesis."""
    train_ids, dev_ids = tuple(train_ids), tuple(dev_ids)
    _validate_task_lists(train_ids, dev_ids)
    if iterations < 1 or batch_size < 1:
        raise ValueError("iterations and batch_size must be positive")
    if synthesize is not None and synthesize_event is not None:
        raise ValueError("Specify only one synthesis callback")
    synthesis_enabled = synthesize is not None or synthesize_event is not None
    if synthesis_enabled and (synthesis_patience < 1 or max_synthesis_events < 1):
        raise ValueError("synthesis_patience and max_synthesis_events must be positive")

    rng = Random(seed)
    train_task_set = set(train_ids)
    batches = batch_sampler(train_ids, batch_size, rng)
    seed_runs = _evaluate_stage(evaluate, dev_ids, seed_prompt, "seed-dev")
    best = Candidate(0, seed_prompt, None, tuple(run.evaluation.score for run in seed_runs))
    candidates = [best]
    history = []
    stalled = 0
    synthetic_ids: list[str] = []
    events: list[SynthesisEvent] = []
    for number in range(1, iterations + 1):
        parent = parent_selector(tuple(candidates), rng)
        batch_ids = tuple(next(batches))
        if len(batch_ids) != batch_size or not train_task_set.issuperset(batch_ids):
            raise ValueError("Batch sampler returned tasks outside train or the wrong batch size")
        result, dev_scores = _optimize_step(
            parent,
            train_ids=batch_ids,
            dev_ids=dev_ids,
            evaluate=evaluate,
            propose=propose,
            on_failure=on_failure,
            stage_prefix=f"iteration-{number:04d}/",
        )
        admitted_id = None
        previous_best_id = best.id
        if dev_scores is not None:
            assert result.candidate_prompt is not None
            admitted = Candidate(len(candidates), result.candidate_prompt, parent.id, dev_scores)
            candidates.append(admitted)
            admitted_id = admitted.id
            if admitted.dev_score > best.dev_score:
                best = admitted
        iteration = SearchIteration(number, parent.id, batch_ids, admitted_id, best.id, result)
        history.append(iteration)
        if on_iteration is not None:
            on_iteration(iteration)
        stalled = stalled + 1 if best.id == previous_best_id else 0
        if (
            synthesis_enabled
            and len(events) < max_synthesis_events
            and stalled >= synthesis_patience
            and number < iterations
        ):
            context = SynthesisContext(len(events) + 1, number, train_ids)
            if synthesize_event is not None:
                generated = synthesize_event(context)
            else:
                assert synthesize is not None
                generated = synthesize()
            admitted_ids = (generated,) if isinstance(generated, str) else tuple(generated or ())
            if admitted_ids:
                _validate_task_lists((*train_ids, *admitted_ids), dev_ids)
                if len(set(admitted_ids)) != len(admitted_ids) or train_task_set.intersection(admitted_ids):
                    raise ValueError("Synthesis returned duplicate train IDs")
                synthetic_ids.extend(admitted_ids)
                train_ids = (*train_ids, *admitted_ids)
                train_task_set.update(admitted_ids)
                refresh = getattr(batches, "refresh_after_synthesis", None)
                if callable(refresh):
                    refresh(admitted_ids)
                else:
                    batches = batch_sampler(train_ids, batch_size, rng)
            events.append(SynthesisEvent(context.number, context.after_iteration, admitted_ids))
            stalled = 0
    return SearchResult(dev_ids, tuple(candidates), tuple(history), best.id, tuple(synthetic_ids), tuple(events))


def _validate_stage_results(results: list[TaskResult], ids: Sequence[str], stage: str) -> list[TaskResult]:
    if tuple(result.task_id for result in results) != tuple(ids):
        raise ValueError(f"{stage} returned results that do not match its task list")
    if any(not 0 <= result.evaluation.score <= 1 for result in results):
        raise ValueError(f"{stage} returned scores outside [0, 1]")
    return results


async def _async_evaluate_stage(
    evaluate: AsyncEvaluateStage, ids: Sequence[str], prompt: str, stage: str
) -> list[TaskResult]:
    results = await evaluate(ids, prompt, stage)
    return _validate_stage_results(results, ids, stage)


async def _async_optimize_step(
    parent: Candidate,
    *,
    train_ids: Sequence[str],
    dev_ids: Sequence[str],
    evaluate: AsyncEvaluateStage,
    propose: AsyncProposePrompt,
    on_failure: AsyncFailureObserver | None,
    stage_prefix: str = "",
) -> tuple[IterationResult, tuple[float, ...] | None]:
    parent_train = await _async_evaluate_stage(evaluate, train_ids, parent.prompt, f"{stage_prefix}parent-train")
    result = IterationResult(
        parent_train_score=mean(run.evaluation.score for run in parent_train),
        parent_dev_score=parent.dev_score,
        status="no_failures",
    )
    failures = [run for run in parent_train if run.evaluation.score < 1]
    if not failures:
        return result, None

    if on_failure is not None:
        for failure in failures:
            await on_failure(parent.id, failure)

    proposal = (await propose(parent.prompt, failures) or "").strip()
    if not proposal or proposal == parent.prompt.strip():
        result.status = "no_proposal"
        return result, None

    result.candidate_prompt = proposal
    candidate_train = await _async_evaluate_stage(evaluate, train_ids, proposal, f"{stage_prefix}candidate-train")
    result.candidate_train_score = mean(run.evaluation.score for run in candidate_train)
    if result.candidate_train_score <= result.parent_train_score:
        result.status = "rejected"
        return result, None

    candidate_dev = await _async_evaluate_stage(evaluate, dev_ids, proposal, f"{stage_prefix}candidate-dev")
    dev_scores = tuple(run.evaluation.score for run in candidate_dev)
    result.candidate_dev_score = mean(dev_scores)
    result.status = "admitted"
    if result.candidate_dev_score > result.parent_dev_score:
        result.selected = "candidate"
    return result, dev_scores


async def async_optimize_once(
    parent_prompt: str,
    *,
    train_ids: Sequence[str],
    dev_ids: Sequence[str],
    evaluate: AsyncEvaluateStage,
    propose: AsyncProposePrompt,
    on_failure: AsyncFailureObserver | None = None,
) -> IterationResult:
    """Screen one revision asynchronously on train, then select on the fixed dev tasks."""
    train_ids, dev_ids = tuple(train_ids), tuple(dev_ids)
    _validate_task_lists(train_ids, dev_ids)
    parent_dev = await _async_evaluate_stage(evaluate, dev_ids, parent_prompt, "parent-dev")
    parent = Candidate(0, parent_prompt, None, tuple(run.evaluation.score for run in parent_dev))
    result, _ = await _async_optimize_step(
        parent,
        train_ids=train_ids,
        dev_ids=dev_ids,
        evaluate=evaluate,
        propose=propose,
        on_failure=on_failure,
    )
    return result


def _encode_rng_state(rng: Random) -> list[Any]:
    version, internal, gauss = rng.getstate()
    return [version, list(internal), gauss]


def _restore_rng_state(rng: Random, raw: list[Any]) -> None:
    rng.setstate((raw[0], tuple(raw[1]), raw[2]))


async def async_optimize(
    seed_prompt: str,
    *,
    train_ids: Sequence[str],
    dev_ids: Sequence[str],
    evaluate: AsyncEvaluateStage,
    propose: AsyncProposePrompt,
    iterations: int,
    batch_size: int,
    seed: int = 0,
    parent_selector: ParentSelector = select_parent,
    batch_sampler: BatchSampler = shuffled_batches,
    on_failure: AsyncFailureObserver | None = None,
    on_iteration: Callable[[SearchIteration], None] | None = None,
    synthesize_event: Callable[[SynthesisContext], Awaitable[SynthesizedIds]] | None = None,
    synthesis_patience: int = 15,
    max_synthesis_events: int = 1,
    checkpoint: SearchCheckpoint | None = None,
    on_checkpoint: Callable[[SearchCheckpoint], None] | None = None,
) -> SearchResult:
    """Run async prompt search with incremental checkpointing and resume support."""
    train_ids, dev_ids = tuple(train_ids), tuple(dev_ids)
    _validate_task_lists(train_ids, dev_ids)
    if iterations < 1 or batch_size < 1:
        raise ValueError("iterations and batch_size must be positive")
    synthesis_enabled = synthesize_event is not None
    if synthesis_enabled and (synthesis_patience < 1 or max_synthesis_events < 1):
        raise ValueError("synthesis_patience and max_synthesis_events must be positive")

    rng = Random(seed)
    if checkpoint is not None:
        if checkpoint.search.dev_ids != dev_ids:
            raise ValueError("Checkpoint dev_ids do not match current dev_ids")
        train_ids = checkpoint.train_ids
        train_task_set = set(train_ids)
        _restore_rng_state(rng, checkpoint.rng_state)
        batches = batch_sampler(train_ids, batch_size, rng)
        restore_sampler = getattr(batches, "restore", None)
        if callable(restore_sampler):
            restore_sampler(checkpoint.sampler_state)
        candidates = list(checkpoint.search.candidates)
        history = list(checkpoint.search.iterations)
        best = candidates[checkpoint.search.best_candidate_id]
        stalled = checkpoint.stalled
        synthetic_ids = list(checkpoint.search.synthetic_train_ids)
        events = list(checkpoint.search.synthesis_events)
    else:
        train_task_set = set(train_ids)
        batches = batch_sampler(train_ids, batch_size, rng)
        seed_runs = await _async_evaluate_stage(evaluate, dev_ids, seed_prompt, "seed-dev")
        best = Candidate(0, seed_prompt, None, tuple(run.evaluation.score for run in seed_runs))
        candidates = [best]
        history = []
        stalled = 0
        synthetic_ids = []
        events = []

    def emit_checkpoint() -> None:
        if on_checkpoint is None:
            return
        sampler_state_fn = getattr(batches, "state", None)
        sampler_state = sampler_state_fn() if callable(sampler_state_fn) else None
        search_snapshot = SearchResult(
            dev_ids, tuple(candidates), tuple(history), best.id, tuple(synthetic_ids), tuple(events),
        )
        on_checkpoint(SearchCheckpoint(search_snapshot, train_ids, stalled, sampler_state, _encode_rng_state(rng)))

    if checkpoint is None:
        emit_checkpoint()

    for number in range(len(history) + 1, iterations + 1):
        parent = parent_selector(tuple(candidates), rng)
        batch_ids = tuple(next(batches))
        if len(batch_ids) != batch_size or not train_task_set.issuperset(batch_ids):
            raise ValueError("Batch sampler returned tasks outside train or the wrong batch size")
        result, dev_scores = await _async_optimize_step(
            parent,
            train_ids=batch_ids,
            dev_ids=dev_ids,
            evaluate=evaluate,
            propose=propose,
            on_failure=on_failure,
            stage_prefix=f"iteration-{number:04d}/",
        )
        admitted_id = None
        previous_best_id = best.id
        if dev_scores is not None:
            assert result.candidate_prompt is not None
            admitted = Candidate(len(candidates), result.candidate_prompt, parent.id, dev_scores)
            candidates.append(admitted)
            admitted_id = admitted.id
            if admitted.dev_score > best.dev_score:
                best = admitted
        iteration = SearchIteration(number, parent.id, batch_ids, admitted_id, best.id, result)
        history.append(iteration)
        if on_iteration is not None:
            on_iteration(iteration)
        stalled = stalled + 1 if best.id == previous_best_id else 0
        if (
            synthesize_event is not None
            and len(events) < max_synthesis_events
            and stalled >= synthesis_patience
            and number < iterations
        ):
            context = SynthesisContext(len(events) + 1, number, train_ids)
            generated = await synthesize_event(context)
            admitted_ids = (generated,) if isinstance(generated, str) else tuple(generated or ())
            if admitted_ids:
                _validate_task_lists((*train_ids, *admitted_ids), dev_ids)
                if len(set(admitted_ids)) != len(admitted_ids) or train_task_set.intersection(admitted_ids):
                    raise ValueError("Synthesis returned duplicate train IDs")
                synthetic_ids.extend(admitted_ids)
                train_ids = (*train_ids, *admitted_ids)
                train_task_set.update(admitted_ids)
                refresh = getattr(batches, "refresh_after_synthesis", None)
                if callable(refresh):
                    refresh(admitted_ids)
                else:
                    batches = batch_sampler(train_ids, batch_size, rng)
            events.append(SynthesisEvent(context.number, context.after_iteration, admitted_ids))
            stalled = 0
        emit_checkpoint()
    return SearchResult(dev_ids, tuple(candidates), tuple(history), best.id, tuple(synthetic_ids), tuple(events))
