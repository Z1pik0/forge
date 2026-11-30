import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .evaluation import Evaluation, TaskResult
from .evidence import redact_model_evidence
from .persistence import atomic_write_json
from .prompts import FAILURE_ASSIGNMENT_PROMPT
from .runner import AsyncNextAction, NextAction


@dataclass(frozen=True)
class FailureObservation:
    parent_id: int
    run: TaskResult

    def as_record(self, directory: Path) -> dict[str, Any]:
        run = self.run
        assert run.trace_path is not None
        trace = Path(run.trace_path).resolve()
        if trace.is_relative_to(directory):
            trace = trace.relative_to(directory)
        return {
            "parent_id": self.parent_id,
            "task_id": run.task_id,
            "instruction": run.instruction,
            "score": run.evaluation.score,
            "stop_reason": run.stop_reason,
            "feedback": run.evaluation.feedback,
            "trace_path": trace.as_posix(),
        }


@dataclass
class FailureCluster:
    cluster_name: str
    failure_description: str
    observations: list[FailureObservation] = field(default_factory=list)

    def summary(self) -> dict[str, str]:
        return {"cluster_name": self.cluster_name, "failure_description": self.failure_description}


@dataclass(frozen=True)
class FailureAssignment:
    cluster_name: str | None
    new_cluster_name: str | None
    new_failure_description: str | None


type FailureClassifier = Callable[[list[dict[str, str]], FailureObservation], FailureAssignment | None]
type AsyncFailureClassifier = Callable[[list[dict[str, str]], FailureObservation], Awaitable[FailureAssignment | None]]


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate field in failure assignment")
    return fields


def _parse_assignment(content: str) -> FailureAssignment | None:
    start, end = "<assignment>", "</assignment>"
    if content.count(start) != 1 or content.count(end) != 1:
        return None
    body, closing_tag, _ = content.partition(start)[2].partition(end)
    if not closing_tag:
        return None
    try:
        data = json.loads(body, object_pairs_hook=_unique_fields)
    except ValueError:
        return None
    keys = {"cluster_name", "new_cluster_name", "new_failure_description"}
    if not isinstance(data, dict) or data.keys() != keys:
        return None
    if any(value is not None and not isinstance(value, str) for value in data.values()):
        return None
    return FailureAssignment(**data)


def _classification_messages(
    catalogue: list[dict[str, str]], observation: FailureObservation
) -> list[dict[str, str]]:
    run = observation.run
    evidence = redact_model_evidence({
        "catalogue": catalogue, "instruction": run.instruction,
        "trace": run.read_trace(), "feedback": run.evaluation.feedback,
    })
    content = (
        f"## Active catalogue\n{json.dumps(evidence['catalogue'], ensure_ascii=False)}\n\n"
        f"## Observation\nParent {observation.parent_id}, task {run.task_id}\n{evidence['instruction']}\n\n"
        f"Score: {run.evaluation.score}\nStop reason: {run.stop_reason}\n\n"
        f"### Ordered trace\n{json.dumps(evidence['trace'], ensure_ascii=False)}"
    )
    if run.evaluation.feedback:
        content += f"\n\n### Evaluator feedback\n{json.dumps(evidence['feedback'], ensure_ascii=False)}"
    return [
        {"role": "system", "content": FAILURE_ASSIGNMENT_PROMPT},
        {"role": "user", "content": content},
    ]


def classify_failure(
    catalogue: list[dict[str, str]], observation: FailureObservation, *, next_action: NextAction
) -> FailureAssignment | None:
    message = next_action(_classification_messages(catalogue, observation))  # type: ignore[arg-type]
    return _parse_assignment(message.content or "")


async def async_classify_failure(
    catalogue: list[dict[str, str]], observation: FailureObservation, *, next_action: AsyncNextAction
) -> FailureAssignment | None:
    message = await next_action(_classification_messages(catalogue, observation))  # type: ignore[arg-type]
    return _parse_assignment(message.content or "")


class FailureMemory:
    def __init__(self, classify: FailureClassifier | None = None) -> None:
        self.classify = classify
        self.epochs: list[list[FailureCluster]] = [[]]

    @property
    def active(self) -> list[FailureCluster]:
        return self.epochs[-1]

    def advance_epoch(self) -> None:
        self.epochs.append([])

    def _apply_assignment(self, observation: FailureObservation, assignment: FailureAssignment | None) -> str | None:
        if assignment is None:
            return None

        by_name = {cluster.cluster_name: cluster for cluster in self.active}
        cluster = None
        if assignment.cluster_name is not None:
            cluster = by_name.get(assignment.cluster_name)
            if cluster is None:
                return None

        name, description = assignment.new_cluster_name, assignment.new_failure_description
        if name is None:
            if cluster is None or description is not None:
                return None
        else:
            if not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", name):
                return None
            if not description or not description.strip():
                return None
            if name in by_name and by_name[name] is not cluster:
                return None
            if cluster is None:
                cluster = FailureCluster(name, description.strip())
                self.active.append(cluster)
            else:
                cluster.cluster_name = name
                cluster.failure_description = description.strip()

        cluster.observations.append(observation)
        return cluster.cluster_name

    def observe(self, parent_id: int, run: TaskResult) -> str | None:
        """Assign one imperfect run. Return the cluster name if the assignment was valid."""
        if self.classify is None:
            raise ValueError("FailureMemory requires a classifier")
        if not 0 <= run.evaluation.score < 1:
            return None
        if run.trace_path is None:
            raise ValueError(f"Failure memory requires a trace for task {run.task_id!r}")
        observation = FailureObservation(parent_id, run)
        assignment = self.classify([cluster.summary() for cluster in self.active], observation)
        return self._apply_assignment(observation, assignment)

    async def async_observe(
        self, parent_id: int, run: TaskResult, *, classify: AsyncFailureClassifier
    ) -> str | None:
        """Assign one imperfect run asynchronously."""
        if not 0 <= run.evaluation.score < 1:
            return None
        if run.trace_path is None:
            raise ValueError(f"Failure memory requires a trace for task {run.task_id!r}")
        observation = FailureObservation(parent_id, run)
        assignment = await classify([cluster.summary() for cluster in self.active], observation)
        return self._apply_assignment(observation, assignment)

    def save(self, path: Path) -> None:
        directory = path.parent.resolve()
        epochs = []
        for clusters in self.epochs:
            records = [
                {
                    **cluster.summary(),
                    "observations": [observation.as_record(directory) for observation in cluster.observations],
                }
                for cluster in clusters
            ]
            epochs.append({"clusters": records})
        snapshot = {"active_epoch": len(epochs) - 1, "epochs": epochs}
        atomic_write_json(path, snapshot)

    @classmethod
    def load(cls, path: Path, classify: FailureClassifier | None = None) -> "FailureMemory":
        directory = path.parent.resolve()
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        memory = cls(classify)
        memory.epochs = []
        for epoch in snapshot["epochs"]:
            clusters: list[FailureCluster] = []
            for entry in epoch["clusters"]:
                observations = []
                for item in entry["observations"]:
                    trace_path = Path(item["trace_path"])
                    if not trace_path.is_absolute():
                        trace_path = (directory / trace_path).resolve()
                    score = float(item["score"])
                    run = TaskResult(
                        task_id=item["task_id"],
                        instruction=item["instruction"],
                        steps=0,
                        stop_reason=item["stop_reason"],
                        evaluation=Evaluation(score=score, success=score >= 1.0, feedback=item.get("feedback", {})),
                        trace_path=str(trace_path),
                    )
                    observations.append(FailureObservation(parent_id=item["parent_id"], run=run))
                clusters.append(FailureCluster(entry["cluster_name"], entry["failure_description"], observations))
            memory.epochs.append(clusters)
        if not memory.epochs:
            memory.epochs = [[]]
        return memory
