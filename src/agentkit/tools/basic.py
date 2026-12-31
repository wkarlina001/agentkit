"""Basic tools used for smoke tests and everyday chat."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field

from ..harness.registry import tool


@tool(read_only=True)
def ping(message: Annotated[str, Field(description="Text to echo back")] = "pong") -> str:
    """Health-check tool. Echoes the message back with a UTC timestamp."""
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return f"ping ok: {message} @ {stamp}"


@tool(read_only=True)
def now(
    timezone_name: Annotated[str, Field(description="IANA timezone name, e.g. Europe/Paris")] = "UTC",
) -> str:
    """Return the current date and time in the given IANA timezone."""
    try:
        tz = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError:
        return f"Unknown timezone: {timezone_name}"
    return datetime.now(tz).isoformat(timespec="seconds")
