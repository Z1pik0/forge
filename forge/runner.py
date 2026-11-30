import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, cast

from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessage,
    ChatCompletionMessageParam,
)

from .environment import Environment

type NextAction = Callable[[list[ChatCompletionMessageParam]], ChatCompletionMessage]
type AsyncNextAction = Callable[[list[ChatCompletionMessageParam]], Awaitable[ChatCompletionMessage]]
type RecordMessage = Callable[[int, dict[str, Any]], None]


def _initial_messages(environment: Environment, system_prompt: str, on_message: RecordMessage | None) -> list[ChatCompletionMessageParam]:
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": environment.instruction},
    ]
    if on_message is not None:
        for initial_message in messages:
            on_message(0, dict(initial_message))
    return messages


def _record_assistant_message(step: int, message: ChatCompletionMessage, on_message: RecordMessage | None) -> None:
    if on_message is None:
        return
    # Opaque provider fields stay in the model history and out of the trace.
    on_message(step, message.model_dump(
        include={
            "role": True,
            "content": True,
            "refusal": True,
            "tool_calls": {"__all__": {
                "id": True,
                "type": True,
                "function": {"name", "arguments"},
                "custom": {"name", "input"},
            }},
        },
        exclude_none=True,
    ))


def _append_assistant_message(messages: list[ChatCompletionMessageParam], message: ChatCompletionMessage) -> None:
    # Keep the original call IDs and provider signatures for the next turn.
    assistant = message.model_dump(include={"role", "content", "tool_calls"}, exclude_none=True)
    messages.append(cast(ChatCompletionAssistantMessageParam, assistant))


def _append_tool_output(
    messages: list[ChatCompletionMessageParam],
    step: int,
    call_id: str,
    output: str,
    on_message: RecordMessage | None,
) -> None:
    tool_message: ChatCompletionMessageParam = {"role": "tool", "tool_call_id": call_id, "content": output}
    messages.append(tool_message)
    if on_message is not None:
        on_message(step, dict(tool_message))


def run_task(
    environment: Environment,
    next_action: NextAction,
    *,
    system_prompt: str,
    max_steps: int = 40,
    on_message: RecordMessage | None = None,
) -> tuple[int, str]:
    """Run one task and return the number of model turns and the stop reason."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    messages = _initial_messages(environment, system_prompt, on_message)

    for step in range(1, max_steps + 1):
        message = next_action(messages)
        _record_assistant_message(step, message, on_message)
        if not message.tool_calls:
            return step, "no_tool_call"

        _append_assistant_message(messages, message)
        for call in message.tool_calls:
            output = environment.execute_tool(call)
            _append_tool_output(messages, step, call.id, output, on_message)
            if environment.task_completed():
                return step, "submitted"

    return max_steps, "max_steps"


async def async_run_task(
    environment: Environment,
    next_action: AsyncNextAction,
    *,
    system_prompt: str,
    max_steps: int = 40,
    on_message: RecordMessage | None = None,
) -> tuple[int, str]:
    """Run one task asynchronously and return the number of model turns and the stop reason."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    instruction_messages = _initial_messages(environment, system_prompt, on_message)

    for step in range(1, max_steps + 1):
        message = await next_action(instruction_messages)
        _record_assistant_message(step, message, on_message)
        if not message.tool_calls:
            return step, "no_tool_call"

        _append_assistant_message(instruction_messages, message)
        for call in message.tool_calls:
            output = await asyncio.to_thread(environment.execute_tool, call)
            _append_tool_output(instruction_messages, step, call.id, output, on_message)
            if await asyncio.to_thread(environment.task_completed):
                return step, "submitted"

    return max_steps, "max_steps"
