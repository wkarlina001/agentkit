"""Mask emails, credentials and home paths in text and nested payloads before they reach a log."""

from __future__ import annotations

import re
from typing import Any

_KEYS = re.compile(
    r"(sk-ant-[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)
_BEARER = re.compile(r"(?i)(authorization:\s*bearer\s+)[A-Za-z0-9._~+/=-]+")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_HOME = re.compile(r"/(?:Users|home)/[^/\s\"'<>]+")
KEEP_EMAILS = ("noreply@anthropic.com", "@users.noreply.github.com", "@example.")


def redact_text(text: str) -> str:
    text = _KEYS.sub("[REDACTED-KEY]", text)
    text = _BEARER.sub(r"\1[REDACTED]", text)
    text = _EMAIL.sub(lambda m: m.group(0) if any(k in m.group(0) for k in KEEP_EMAILS) else "[REDACTED-EMAIL]", text)
    return _HOME.sub("~", text)


def redact_obj(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [redact_obj(v) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_obj(v) for v in value)
    if isinstance(value, dict):
        return {k: redact_obj(v) for k, v in value.items()}
    return value
