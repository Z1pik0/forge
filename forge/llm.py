import os
from dataclasses import asdict, dataclass
from typing import Any

from diskcache import Cache
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam

from .cache import make_cache_key


def client_options_from_env() -> dict[str, Any]:
    """Read shared HTTP timeout and retry settings for OpenAI-compatible clients."""
    options: dict[str, Any] = {}
    if raw_timeout := os.getenv("FORGE_REQUEST_TIMEOUT", "").strip():
        try:
            timeout = float(raw_timeout)
        except ValueError:
            raise ValueError("FORGE_REQUEST_TIMEOUT must be a positive number") from None
        if timeout <= 0:
            raise ValueError("FORGE_REQUEST_TIMEOUT must be a positive number")
        options["timeout"] = timeout
    else:
        options["timeout"] = 120.0

    if raw_retries := os.getenv("FORGE_MAX_RETRIES", "").strip():
        try:
            retries = int(raw_retries)
        except ValueError:
            raise ValueError("FORGE_MAX_RETRIES must be a non-negative integer") from None
        if retries < 0:
            raise ValueError("FORGE_MAX_RETRIES must be a non-negative integer")
        options["max_retries"] = retries
    else:
        options["max_retries"] = 4

    return options


@dataclass(frozen=True)
class ModelSettings:
    model: str
    reasoning_effort: str | None = None
    temperature: float | None = None
    max_completion_tokens: int | None = None

    @classmethod
    def from_env(cls, prefix: str, *, fallback_model: str = "") -> "ModelSettings":
        def read(name: str) -> str:
            return os.getenv(f"{prefix}_{name}", "").strip()

        model = read("MODEL") or fallback_model
        if not model:
            raise ValueError(f"Set {prefix}_MODEL in .env or in your environment.")
        effort = read("REASONING_EFFORT").lower()
        levels = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
        if effort and effort not in levels:
            raise ValueError(f"{prefix}_REASONING_EFFORT must be one of: {', '.join(levels)}")

        temperature = None
        if raw := read("TEMPERATURE"):
            try:
                temperature = float(raw)
            except ValueError:
                raise ValueError(f"{prefix}_TEMPERATURE must be a number between 0 and 2") from None
            if not 0 <= temperature <= 2:
                raise ValueError(f"{prefix}_TEMPERATURE must be between 0 and 2")

        max_tokens = None
        if raw := read("MAX_COMPLETION_TOKENS"):
            try:
                max_tokens = int(raw)
            except ValueError:
                raise ValueError(f"{prefix}_MAX_COMPLETION_TOKENS must be a positive integer") from None
            if max_tokens < 1:
                raise ValueError(f"{prefix}_MAX_COMPLETION_TOKENS must be a positive integer")

        return cls(model, effort or None, temperature, max_tokens)

    def request_options(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}


def _prepare_completion_request(
    base_url: Any,
    *,
    model: str,
    messages: list[ChatCompletionMessageParam] | str,
    options: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    if options.get("stream"):
        raise ValueError("The chat completion cache requires a non-streaming response.")
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]

    payload = {"model": model, "messages": messages, **options}
    key = make_cache_key({"base_url": str(base_url), "payload": payload})
    return key, payload


def chat_completion(
    client: OpenAI,
    cache: Cache,
    *,
    model: str,
    messages: list[ChatCompletionMessageParam] | str,
    expire: int | None = None,
    **options: Any,
) -> ChatCompletion:
    key, payload = _prepare_completion_request(client.base_url, model=model, messages=messages, options=options)
    cached_data = cache.get(key)
    if cached_data is not None:
        return ChatCompletion(**cached_data)

    response = client.chat.completions.create(**payload)
    cache.set(key, response.model_dump(), expire=expire)
    return response


async def async_chat_completion(
    client: AsyncOpenAI,
    cache: Cache,
    *,
    model: str,
    messages: list[ChatCompletionMessageParam] | str,
    expire: int | None = None,
    **options: Any,
) -> ChatCompletion:
    key, payload = _prepare_completion_request(client.base_url, model=model, messages=messages, options=options)
    cached_data = cache.get(key)
    if cached_data is not None:
        return ChatCompletion(**cached_data)

    response = await client.chat.completions.create(**payload)
    cache.set(key, response.model_dump(), expire=expire)
    return response

