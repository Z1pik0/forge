from collections.abc import Callable

import openai
from openai.types.chat import ChatCompletionMessageToolCallUnion
from pydantic import BaseModel, Field, StrictStr, ValidationError


class RunCode(BaseModel, extra="forbid"):
    """Execute Python code in the stateful sandbox shell and return stdout or traceback."""

    code: StrictStr = Field(
        description=(
            "Raw Python code to execute in the persistent shell (without markdown code fences). "
            "Use print(...) to inspect values."
        )
    )


tools = [openai.pydantic_function_tool(RunCode, name="run_code")]


def execute_tool(execute_code: Callable[[str], str], call: ChatCompletionMessageToolCallUnion) -> str:
    if call.type != "function" or call.function.name != "run_code":
        return "Unknown tool. Use run_code."
    try:
        arguments = RunCode.parse_raw(call.function.arguments)
    except ValidationError as error:
        return f"Invalid run_code arguments: {error}"
    return execute_code(arguments.code)
