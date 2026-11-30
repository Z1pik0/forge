import ast
import json
import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from textwrap import indent
from typing import Any

from pydantic import BaseModel, Field, StrictBool, StrictFloat, StrictInt, StrictStr

from .appworld_adapter import open_appworld_task
from .appworld_synthesis import _write_task
from .authoring_agent import Tool


_EVALUATION = """\
import json
from collections import Counter


def evaluate(test, public_data, private_data, main_user, models, ground_truth_answer):
    task = models.end.supervisor.Task.all()[0]
    with test("task submitted successfully"):
        test.case(task.status, "==", "success")
    if ground_truth_answer is not None:
        with test("answer matches instruction"):
            test.answer(json.loads(task.answer), ground_truth_answer)
    expected = private_data["state"]
    with test("changed models match instruction"):
        test.case(models.changed_model_names(), "==", set(expected))
    for model, operations in expected.items():
        with test(f"changes match instruction for {model}"):
            changes = models.changed_records(model)
            for operation, actual in zip(("added", "updated", "removed"), changes):
                rows = operations.get(operation, [])
                test.case(len(actual), "==", len(rows))
                if rows:
                    keys = tuple(sorted(rows[0]))
                    actual_values = [[record.dict()[key] for key in keys] for record in actual]
                    expected_values = [[row[key] for key in keys] for row in rows]
                    test.case(
                        Counter(json.dumps(values, sort_keys=True, default=str) for values in actual_values),
                        "==",
                        Counter(json.dumps(values, sort_keys=True) for values in expected_values),
                    )
"""

_OPERATIONS = {"added", "updated", "removed"}
_TABLE_CHANGE = re.compile(r'^\s*(INSERT(?: OR REPLACE)? INTO|UPDATE|DELETE FROM)\s+"?(\w+)', re.I)


class InspectApi(BaseModel, extra="forbid"):
    """List apps with an empty app, list APIs for an app or read the full doc for one API."""

    app: StrictStr = ""
    api: StrictStr = ""
    query: StrictStr = ""


class InspectWorld(BaseModel, extra="forbid"):
    """Call a documented GET API in a fresh source world. Login is handled internally."""

    app: StrictStr
    api: StrictStr
    arguments: dict[str, Any] = Field(default_factory=dict)


class DraftTask(BaseModel, extra="forbid"):
    """Save a revised task. Both code snippets run in the AppWorld shell and must submit an answer."""

    instruction: StrictStr = Field(description="User-facing AppWorld instruction.")
    required_apps: list[StrictStr]
    expected_answer: StrictInt | StrictFloat | StrictStr | None = Field(
        ..., nullable=True, description="Exact expected answer. Use null for a task scored only on state changes."
    )
    expected_state: dict[str, dict[str, list[dict[str, Any]]]] = Field(
        description="app.Model -> added/updated/removed -> rows of expected field values. Use {} for read-only tasks."
    )
    reference_code: StrictStr = Field(description="Standalone correct AppWorld Python solution.")
    control_code: StrictStr = Field(description="Standalone plausible solution exhibiting the assigned mistake.")


class ValidateDraft(BaseModel, extra="forbid"):
    """Run the reference and control in two fresh worlds. Return test failures, tracebacks and state diffs."""


class ProbeSolution(BaseModel, extra="forbid"):
    """Test independently written AppWorld Python against the frozen draft in a fresh world."""

    code: StrictStr


class GeneratorDecision(BaseModel, extra="forbid"):
    """Finish task authoring: pass ready=true after validate_draft passes, or ready=false to decline."""

    ready: StrictBool


class VerifierDecision(BaseModel, extra="forbid"):
    """Submit the final verification judgment after calling validate_draft."""

    validity: StrictBool = Field(description="Whether the task is coherent, solvable, and matches its evaluation.")
    faithfulness: StrictBool = Field(description="Whether the task meaningfully probes the failure mechanism and mutation.")
    reason: StrictStr = Field(description="Short justification for the verdict.")


def _compiled_solution(code: str) -> str:
    if not code.strip() or len(code) > 12000:
        raise ValueError("Provide non-empty AppWorld Python of at most 12000 characters")
    solution = "def solution(apis, requester):\n" + indent(code.strip(), "    ") + "\n"
    try:
        ast.parse(solution)
    except SyntaxError as error:
        raise ValueError(f"Invalid Python on line {error.lineno}: {error.msg}") from error
    return solution


def _read_journal(path: Path) -> list:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _state_diff(initial: Path, final: Path) -> dict:
    diff = {}
    for journal in sorted(final.glob("*.jsonl")):
        if journal.stem == "supervisor":
            continue
        prior = _read_journal(initial / journal.name)
        current = _read_journal(journal)
        if current[: len(prior)] != prior:
            diff[journal.stem] = {"initial_entries": len(prior), "final_entries": len(current), "rewritten": True}
            continue
        changes = current[len(prior):]
        if changes:
            summary: dict[str, int] = {}
            for sql, *_ in changes:
                match = _TABLE_CHANGE.search(sql)
                key = " ".join(match.groups()) if match else "other"
                summary[key] = summary.get(key, 0) + 1
            diff[journal.stem] = {"operations": summary, "sample_sql": [change[0] for change in changes[:5]]}
    return diff


class AuthoringSession:
    def __init__(
        self,
        source_id: str,
        tasks_dir: Path,
        experiment_name: str,
        environment_url: str | None = None,
        *,
        remote_docker: bool = False,
        open_task: Callable[[str, str], AbstractContextManager[Any]] | None = None,
    ):
        self.source_id = source_id
        self.tasks_dir = tasks_dir
        self.experiment_name = experiment_name
        self.environment_url = environment_url
        self.remote_docker = remote_docker
        self.open_task = open_task
        self.docs_dir = tasks_dir.parent / "api_docs" / "standard"
        self.apps = sorted(path.stem for path in self.docs_dir.glob("*.json") if path.stem != "admin")
        self.revision = 0
        self.draft: DraftTask | None = None
        self.task_id: str | None = None
        self.validation: dict | None = None
        self.probed_passed = False
        self.runs = 0

    def tools(self, *, generator: bool) -> dict[str, Tool]:
        common = {
            "inspect_api": Tool(InspectApi, self.inspect_api),
            "inspect_world_state": Tool(InspectWorld, self.inspect_world),
            "validate_draft": Tool(ValidateDraft, self.validate),
        }
        if generator:
            return {
                **common,
                "save_draft": Tool(DraftTask, self.save, edits_draft=True),
                "submit_decision": Tool(GeneratorDecision, self.submit_generator_decision, finishes=True),
            }
        return {
            **common,
            "test_solution": Tool(ProbeSolution, self.test_solution),
            "submit_decision": Tool(VerifierDecision, self.submit_verifier_decision, finishes=True),
        }

    def _open(self, task_id: str, stage: str):
        self.runs += 1
        experiment_name = f"{self.experiment_name}/{self.runs:03d}-{stage}"
        if self.open_task is not None:
            return self.open_task(task_id, experiment_name)
        return open_appworld_task(
            task_id,
            experiment_name=experiment_name,
            environment_url=self.environment_url,
            remote_docker=self.remote_docker,
        )

    def inspect_api(self, app: str, api: str, query: str) -> Any:
        if not app:
            return {"apps": self.apps}
        if app not in self.apps:
            raise ValueError(f"Unknown app {app!r}")
        docs = json.loads((self.docs_dir / f"{app}.json").read_text(encoding="utf-8"))
        if api:
            return docs[api]
        matches = [
            {"api": name, "method": doc["method"], "description": doc["description"]}
            for name, doc in docs.items()
            if query.lower() in f"{name} {doc['description']}".lower()
        ]
        return {"total": len(matches), "apis": matches[:12]}

    def inspect_world(self, app: str, api: str, arguments: dict[str, Any]) -> Any:
        doc = self.inspect_api(app, api, "")
        if not api or doc.get("method") != "GET" or (app == "supervisor" and api == "show_account_passwords"):
            raise ValueError("Use a documented read-only API that does not return credentials")
        names = {param["name"] for param in doc["parameters"]}
        if not arguments.keys() <= names - {"access_token"}:
            raise ValueError("Use documented arguments. Access tokens are injected.")
        if "page_limit" in names:
            arguments.setdefault("page_limit", 8)
        authenticate = ""
        if "access_token" in names:
            authenticate = f"""
profile = apis.supervisor.show_profile()
accounts = apis.supervisor.show_account_passwords()
password = next(account["password"] for account in accounts if account["account_name"] == {app!r})
kwargs["access_token"] = apis.{app}.login(username=profile["email"], password=password)["access_token"]
"""
        with self._open(self.source_id, "inspect") as env:
            output = env.world.execute(
                f"import json\nkwargs = {arguments!r}\n"
                + authenticate
                + f"\nprint(json.dumps(apis.{app}.{api}(**kwargs), default=str))"
            )
        return output

    def save(self, **draft: Any) -> dict:
        parsed = DraftTask(**draft)
        if not parsed.instruction.strip() or len(parsed.instruction) > 2500:
            raise ValueError("Provide an instruction of 1–2500 characters")
        if not parsed.required_apps or set(parsed.required_apps) - set(self.apps) or "supervisor" in parsed.required_apps:
            raise ValueError("Specify only documented non-supervisor apps involved in the task (do not include 'supervisor')")
        if parsed.expected_answer is None and not parsed.expected_state:
            raise ValueError("Provide an answer or observable state changes")
        for model, operations in parsed.expected_state.items():
            if not re.fullmatch(r"\w+\.[A-Z]\w*", model) or model.split(".")[0] not in parsed.required_apps:
                raise ValueError(
                    f"Invalid state model: {model}. Use {{}} for read-only tasks or '<app>.<ModelName>' for a listed required app"
                )
            if not operations or operations.keys() - _OPERATIONS:
                raise ValueError(f"Use added, updated, or removed for {model}")
            for rows in operations.values():
                if not rows or len(rows) > 50 or not rows[0] or any(row.keys() != rows[0].keys() for row in rows):
                    raise ValueError("Provide 1–50 expected rows with matching nonempty field sets")
        reference = _compiled_solution(parsed.reference_code)
        _compiled_solution(parsed.control_code)
        tests = [
            ("task submitted successfully", "no_op_fail"),
            ("changed models match instruction", "no_op_fail" if parsed.expected_state else "no_op_pass"),
        ]
        if parsed.expected_answer is not None:
            tests.append(("answer matches instruction", "no_op_fail"))
        tests.extend((f"changes match instruction for {model}", "no_op_fail") for model in parsed.expected_state)
        task_id = _write_task(
            self.tasks_dir, self.source_id, parsed.instruction, reference, parsed.expected_answer,
            required_apps=tuple(sorted(set(parsed.required_apps))), evaluation=_EVALUATION,
            test_data=[{"requirement": name, "label": label} for name, label in tests],
            private_data={"state": parsed.expected_state},
        )
        self.revision += 1
        self.draft, self.task_id, self.validation = parsed, task_id, None
        self.probed_passed = False
        return {"revision": self.revision, "task_id": self.task_id, "next": "validate_draft"}

    def _run(self, code: str, label: str) -> dict:
        if self.task_id is None:
            raise ValueError("Save the draft first")
        solution = _compiled_solution(code)
        with self._open(self.task_id, label) as env:
            output = env.world.execute(solution + "\nsolution(apis, requester)")
            final = Path(env.world.output_directory) / "dbs"
            diff = _state_diff(self.tasks_dir / self.task_id / "dbs", final)
            tracker = env.world.evaluate()
            return {
                "passed": tracker.pass_count, "total": tracker.num_tests,
                "success": tracker.success,
                "submitted": any(passed["requirement"] == "task submitted successfully" for passed in tracker.passes),
                "output": output, "failures": tracker.failures, "state_diff": diff,
            }

    def validate(self) -> dict:
        if self.draft is None:
            raise ValueError("Save the draft first")
        reference = self._run(self.draft.reference_code, "reference")
        control = self._run(self.draft.control_code, "control")
        passed = (
            reference["submitted"] and reference["success"]
            and control["submitted"] and not control["success"]
            and all(not result["output"].startswith("Execution failed") for result in (reference, control))
        )
        self.validation = {"revision": self.revision, "passed": passed, "reference": reference, "control": control}
        return self.validation

    def test_solution(self, code: str) -> dict:
        result = self._run(code, "verifier")
        if result["submitted"] and result["success"]:
            self.probed_passed = True
        return result

    def submit_generator_decision(self, ready: bool) -> dict[str, Any]:
        if ready and (self.validation is None or not self.validation["passed"]):
            raise ValueError("Call validate_draft and ensure passed=true before submitting ready=true")
        return {"ready": ready}

    def submit_verifier_decision(self, validity: bool, faithfulness: bool, reason: str) -> dict[str, Any]:
        if self.validation is None:
            raise ValueError("Call validate_draft before submitting your verification decision")
        if validity and faithfulness and not self.probed_passed:
            raise ValueError(
                "Run test_solution with an independently written complete solution and confirm it passes before approving"
            )
        if not reason.strip():
            raise ValueError("Provide a non-empty reason")
        return {"validity": validity, "faithfulness": faithfulness, "reason": reason.strip()}
