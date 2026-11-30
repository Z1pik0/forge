import re
from collections.abc import Iterator
from typing import Any


_CREDENTIAL_FIELD = r"(?:[\w]+_)?(?:password|access_token|refresh_token|api_key)"
_CREDENTIAL_KEY = re.compile(_CREDENTIAL_FIELD, re.I)
_CREDENTIAL = re.compile(
    rf"""(?i)\b{_CREDENTIAL_FIELD}['"]?\s*[:=]\s*"""
    r"""(?P<quote>['"])(?P<value>(?:(?!(?P=quote))[^\\\r\n]|\\[^\r\n])+)(?P=quote)"""
)
_SENSITIVE_TEXT = re.compile(
    r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b"
    r"|\beyJ[\w-]+\.[\w-]+\.[\w-]+\b"
    r"|\b(?:AIza[\w-]{25,}|sk-[\w-]{18,}|AQ\.[\w-]{24,})\b"
)


def _credential_values(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        text = value.replace(r"\"", '"').replace(r"\'", "'")
        for match in _CREDENTIAL.finditer(text):
            yield match["value"]
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and _CREDENTIAL_KEY.fullmatch(key) and isinstance(item, str):
                yield item
            yield from _credential_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _credential_values(item)


def redact_model_evidence(value: Any) -> Any:
    """Mask simulator credentials in the copy of the evidence sent to the optimizer."""
    secrets = {
        secret for secret in _credential_values(value)
        if len(secret) >= 5 and secret.casefold() not in {"string", "password"}
    }
    known = None
    if secrets:
        ordered_secrets = sorted(secrets, key=lambda secret: (-len(secret), secret))
        known = re.compile("|".join(map(re.escape, ordered_secrets)))

    def redact(item: Any) -> Any:
        if isinstance(item, str):
            item = _SENSITIVE_TEXT.sub("[redacted]", item)
            if known is not None:
                item = known.sub("[redacted]", item)
        elif isinstance(item, dict):
            return {key: redact(entry) for key, entry in item.items()}
        elif isinstance(item, (list, tuple)):
            return [redact(entry) for entry in item]
        return item

    return redact(value)
