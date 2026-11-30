import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam, ChatCompletionToolUnionParam
from pydantic import BaseModel

from .evidence import redact_model_evidence


type AuthoringModel = Callable[
    [list[ChatCompletionMessageParam], list[ChatCompletionToolUnionParam]], ChatCompletionMessage
]
type AsyncAuthoringModel = Callable[
    [list[ChatCompletionMessageParam], list[ChatCompletionToolUnionParam]], Awaitable[ChatCompletionMessage]
]


@dataclass(frozen=True)
class Tool:
    schema: type[BaseModel]
    run: Callable[..., Any]
    edits_draft: bool = False
    finishes: bool = False


@dataclass
class AgentRun:
    decision: dict[str, Any] | None
    status: str
    trace: list[dict[str, Any]]


def bounded_output(value: Any, *, limit: int = 4800, items: int = 12) -> str:
    """Keep useful prefixes and the end of tracebacks within the output budget."""
    if isinstance(value, str):
        try:
            data = json.loads(value)
            if isinstance(data, (list, dict)):
                value = data
        except ValueError:
            pass
    value = redact_model_evidence(value)
    if isinstance(value, list) and len(value) > items:
        value = {"items": value[:items], "truncated": {"total_items": len(value)}}
    elif isinstance(value, dict) and len(value) > items:
        value = {"items": dict(list(value.items())[:items]), "truncated": {"total_keys": len(value)}}
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return text
    marker = f"\n[truncated: {len(text)} characters, {len(text.encode('utf-8'))} bytes]\n"
    if limit <= len(marker) + 1:
        return marker[:limit]
    keep = (limit - len(marker)) // 2
    return text[:keep] + marker + text[-keep:]


def _prepare_authoring_schemas(
    tools: Mapping[str, Tool],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    schemas = []
    finish_schemas = []
    for name, tool in tools.items():
        schema = {
            "type": "function",
            "function": {"name": name, "description": tool.schema.__doc__ or name, "parameters": tool.schema.schema()},
        }
        schemas.append(schema)
        if tool.finishes:
            finish_schemas.append(schema)
    return schemas, finish_schemas


def _budget_prompt(remaining: int, has_finish_tool: bool) -> str:
    budget = f"Tool loop budget: {remaining} model turns left."
    if remaining <= 2:
        budget += (
            " Finalize with the decision tool when ready, or return a rejection."
            if has_finish_tool
            else " Finalize with the requested JSON when ready, or return a rejection."
        )
    elif remaining <= 5:
        budget += " Warning: approaching the turn limit; wrap up exploration, validate, and prepare to finalize."
    if remaining == 1:
        budget += (
            " This is the final turn. Call the decision tool now."
            if has_finish_tool
            else " This is the final turn. Return JSON now."
        )
    return budget


def _parse_text_decision(content: str | None) -> tuple[dict[str, Any] | None, str]:
    try:
        decision = json.loads(content or "")
    except ValueError:
        decision = None
    valid = isinstance(decision, dict)
    return (decision if valid else None), ("finished" if valid else "invalid_decision")


def _compact_history(history: list[ChatCompletionMessageParam], tool_results: list[int]) -> None:
    for index in tool_results[:-4]:
        content = history[index]["content"]
        if len(content) > 500:
            history[index] = {**history[index], "content": bounded_output(content, limit=500, items=3)}


def _dispatch_authoring_call(
    call: Any,
    *,
    index: int,
    step: int,
    tools: Mapping[str, Tool],
    seen: dict[tuple[str, str], int],
    saved_draft: tuple[str, str] | None,
) -> tuple[str, str, Any, bool, dict[str, Any] | None, tuple[str, str] | None, bool]:
    name, arguments, result = "", "", "Use a named function tool."
    decision: dict[str, Any] | None = None
    finished = False
    loop_detected = False
    if call.type == "function":
        name, arguments = call.function.name, call.function.arguments
        if index >= 4:
            result = "Tool call limit per turn exceeded."
        elif name not in tools:
            result = f"Unknown tool: {name}"
        elif len(arguments) > 32000:
            result = "Tool arguments exceed 32000 characters."
        else:
            try:
                tool = tools[name]
                parsed = tool.schema.parse_raw(arguments).dict()
                key = (name, json.dumps(parsed, sort_keys=True))
                seen[key] = seen.get(key, 0) + 1
                if seen[key] >= 3:
                    loop_detected = True
                    return name, arguments, "Repeated identical tool call.", False, None, saved_draft, loop_detected
                result = tool.run(**parsed)
                if tool.edits_draft and key != saved_draft:
                    seen.clear()
                    saved_draft = key
                if tool.finishes:
                    finished = True
                    decision = result if isinstance(result, dict) else parsed
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                result = {"error": str(error), "error_type": type(error).__name__}
    return name, arguments, result, finished, decision, saved_draft, loop_detected


def run_authoring_agent(
    prompt: str,
    context: dict,
    tools: Mapping[str, Tool],
    next_action: AuthoringModel,
    *,
    max_steps: int = 32,
) -> AgentRun:
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    schemas, finish_schemas = _prepare_authoring_schemas(tools)
    system = {"role": "system", "content": prompt}
    history: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": json.dumps(redact_model_evidence(context), ensure_ascii=False)}
    ]
    trace: list[dict[str, Any]] = []
    seen: dict[tuple[str, str], int] = {}
    saved_draft: tuple[str, str] | None = None
    tool_results: list[int] = []
    for step in range(1, max_steps + 1):
        remaining = max_steps - step + 1
        budget = _budget_prompt(remaining, bool(finish_schemas))
        request = [{**system, "content": f"{system['content']}\n\n{budget}"}, *history]
        message = next_action(request, schemas if remaining > 1 else finish_schemas)
        if not message.tool_calls:
            decision, status = _parse_text_decision(message.content)
            return AgentRun(decision, status, trace)
        if remaining == 1 and not finish_schemas:
            break
        history.append(message.model_dump(include={"role", "content", "tool_calls"}, exclude_none=True))
        for index, call in enumerate(message.tool_calls):
            name, arguments, result, finished, decision, saved_draft, loop_detected = _dispatch_authoring_call(
                call, index=index, step=step, tools=tools, seen=seen, saved_draft=saved_draft,
            )
            if loop_detected:
                trace.append({"step": step, "tool": name, "output": result})
                return AgentRun(None, "tool_loop", trace)
            output = bounded_output(result)
            trace.append({
                "step": step, "tool": name, "arguments": bounded_output(arguments, limit=1800), "output": output,
            })
            if finished:
                return AgentRun(decision, "finished", trace)
            tool_results.append(len(history))
            history.append({"role": "tool", "tool_call_id": call.id, "content": output})
        if remaining == 1:
            break
        _compact_history(history, tool_results)
    return AgentRun(None, "max_steps", trace)


async def async_run_authoring_agent(
    prompt: str,
    context: dict,
    tools: Mapping[str, Tool],
    next_action: AsyncAuthoringModel,
    *,
    max_steps: int = 32,
) -> AgentRun:
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    schemas, finish_schemas = _prepare_authoring_schemas(tools)
    system = {"role": "system", "content": prompt}
    history: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": json.dumps(redact_model_evidence(context), ensure_ascii=False)}
    ]
    trace: list[dict[str, Any]] = []
    seen: dict[tuple[str, str], int] = {}
    saved_draft: tuple[str, str] | None = None
    tool_results: list[int] = []
    for step in range(1, max_steps + 1):
        remaining = max_steps - step + 1
        budget = _budget_prompt(remaining, bool(finish_schemas))
        request = [{**system, "content": f"{system['content']}\n\n{budget}"}, *history]
        message = await next_action(request, schemas if remaining > 1 else finish_schemas)
        if not message.tool_calls:
            decision, status = _parse_text_decision(message.content)
            return AgentRun(decision, status, trace)
        if remaining == 1 and not finish_schemas:
            break
        history.append(message.model_dump(include={"role", "content", "tool_calls"}, exclude_none=True))
        for index, call in enumerate(message.tool_calls):
            name, arguments, result, finished, decision, saved_draft, loop_detected = await asyncio.to_thread(
                _dispatch_authoring_call,
                call, index=index, step=step, tools=tools, seen=seen, saved_draft=saved_draft,
            )
            if loop_detected:
                trace.append({"step": step, "tool": name, "output": result})
                return AgentRun(None, "tool_loop", trace)
            output = bounded_output(result)
            trace.append({
                "step": step, "tool": name, "arguments": bounded_output(arguments, limit=1800), "output": output,
            })
            if finished:
                return AgentRun(decision, "finished", trace)
            tool_results.append(len(history))
            history.append({"role": "tool", "tool_call_id": call.id, "content": output})
        if remaining == 1:
            break
        _compact_history(history, tool_results)
    return AgentRun(None, "max_steps", trace)
