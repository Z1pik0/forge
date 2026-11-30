import inspect
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from openai.types.chat import ChatCompletionMessage
from pydantic import BaseModel

from forge.agentic_synthesis import synthesize_agentic_tasks
from forge.appworld_authoring import AuthoringSession, GeneratorDecision, VerifierDecision
from forge.authoring_agent import Tool, bounded_output, run_authoring_agent


class NoArguments(BaseModel):
    pass


class DraftArguments(BaseModel):
    revision: int


def tool_call(name, **arguments):
    return ChatCompletionMessage(role="assistant", tool_calls=[{
        "id": name, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }])


class AuthoringAgentTests(TestCase):
    def test_repairs_can_run_validation_for_three_revisions(self):
        save = Mock(return_value={"saved": True})
        validate = Mock(side_effect=[
            {"passed": False, "output": "KeyError"},
            {"passed": False, "state_diff": {"spotify": "wrong state"}},
            {"passed": True},
        ])
        model = Mock(side_effect=[
            tool_call("save", revision=1), tool_call("validate"),
            tool_call("save", revision=2), tool_call("validate"),
            tool_call("save", revision=3), tool_call("validate"),
            ChatCompletionMessage(role="assistant", content='{"ready":true}'),
        ])
        result = run_authoring_agent("Create a draft", {}, {
            "save": Tool(DraftArguments, save, edits_draft=True),
            "validate": Tool(NoArguments, validate),
        }, model, max_steps=7)
        self.assertEqual(result.decision, {"ready": True})
        self.assertEqual(validate.call_count, 3)
        self.assertIn("KeyError", model.call_args_list[2].args[0][-1]["content"])
        self.assertIn("2 model turns left", model.call_args_list[-2].args[0][0]["content"])
        self.assertEqual(model.call_args.args[1], [])

    def test_repeated_tool_arguments_stop_before_third_execution(self):
        probe = Mock(return_value="unchanged")
        model = Mock(return_value=tool_call("probe"))
        result = run_authoring_agent("Probe", {}, {"probe": Tool(NoArguments, probe)}, model)
        self.assertEqual(result.status, "tool_loop")
        self.assertEqual(probe.call_count, 2)

    def test_output_is_limited_and_credentials_are_redacted(self):
        result = json.loads(bounded_output([{"password": "simulator-secret"}] * 30, items=2))
        self.assertEqual(result["truncated"]["total_items"], 30)
        self.assertEqual(result["items"], [{"password": "[redacted]"}] * 2)
        traceback = bounded_output("Execution failed\n" + "x" * 8000 + "\nKeyError: title", limit=400)
        self.assertLessEqual(len(traceback), 400)
        self.assertIn("truncated", traceback)
        self.assertTrue(traceback.endswith("KeyError: title"))

    def test_warns_five_turns_before_limit_and_uses_higher_default_budget(self):
        self.assertEqual(inspect.signature(run_authoring_agent).parameters["max_steps"].default, 32)
        self.assertEqual(inspect.signature(synthesize_agentic_tasks).parameters["max_steps"].default, 25)
        save = Mock(return_value={"saved": True})
        model = Mock(side_effect=[
            tool_call("save", revision=1),
            tool_call("save", revision=2),
            ChatCompletionMessage(role="assistant", content='{"ready":true}'),
        ])
        result = run_authoring_agent(
            "Create a draft", {}, {"save": Tool(DraftArguments, save, edits_draft=True)}, model, max_steps=6,
        )
        self.assertEqual(result.decision, {"ready": True})
        step1_system = model.call_args_list[0].args[0][0]["content"]
        step2_system = model.call_args_list[1].args[0][0]["content"]
        self.assertIn("6 model turns left.", step1_system)
        self.assertNotIn("Warning:", step1_system)
        self.assertIn("5 model turns left.", step2_system)
        self.assertIn("Warning:", step2_system)

    def test_finish_tool_validates_with_pydantic_and_recovers_from_precondition_error(self):
        validated = False

        def validate():
            nonlocal validated
            validated = True
            return {"passed": True}

        def submit_decision(validity: bool, faithfulness: bool, reason: str):
            if not validated:
                raise ValueError("Call validate_draft before submitting")
            return {"validity": validity, "faithfulness": faithfulness, "reason": reason}

        model = Mock(side_effect=[
            tool_call("submit_decision", validity=True, faithfulness=True, reason="early"),
            tool_call("validate_draft"),
            tool_call("submit_decision", validity=True, faithfulness=True, reason="verified"),
        ])
        result = run_authoring_agent("Verify draft", {}, {
            "validate_draft": Tool(NoArguments, validate),
            "submit_decision": Tool(VerifierDecision, submit_decision, finishes=True),
        }, model, max_steps=3)
        self.assertEqual(result.status, "finished")
        self.assertEqual(result.decision, {"validity": True, "faithfulness": True, "reason": "verified"})
        self.assertIn("Call validate_draft before submitting", model.call_args_list[1].args[0][-1]["content"])
        final_schemas = model.call_args_list[-1].args[1]
        self.assertEqual([schema["function"]["name"] for schema in final_schemas], ["submit_decision"])

    def test_generator_and_verifier_decision_models_reject_string_booleans(self):
        with self.assertRaises(ValueError):
            GeneratorDecision.parse_raw('{"ready": "true"}')
        with self.assertRaises(ValueError):
            VerifierDecision.parse_raw('{"validity": "true", "faithfulness": true, "reason": "ok"}')

    def test_verifier_approval_requires_passing_test_solution_while_rejection_does_not(self):
        session = AuthoringSession("82e2fac_1", Path("tasks"), "exp")
        session.task_id = "draft_1"
        session.validation = {"passed": True}

        with self.assertRaises(ValueError):
            session.submit_verifier_decision(True, True, "looks ok")

        rejected = session.submit_verifier_decision(False, True, "reference omitted pagination")
        self.assertEqual(rejected["validity"], False)

        with patch.object(session, "_run", return_value={"submitted": True, "success": False}):
            session.test_solution("apis.supervisor.complete_task(answer='wrong')")
        with self.assertRaises(ValueError):
            session.submit_verifier_decision(True, True, "still failing")

        with patch.object(session, "_run", return_value={"submitted": True, "success": True}):
            session.test_solution("apis.supervisor.complete_task(answer='right')")
        approved = session.submit_verifier_decision(True, True, "verified independently")
        self.assertEqual(approved["validity"], True)
