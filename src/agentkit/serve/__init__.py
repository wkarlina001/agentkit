"""Expose the suite to other programs: an MCP server (Claude Code, Cursor, Claude Desktop) and an
OpenAI-compatible HTTP API (Open WebUI and any chat client that speaks it)."""

from .core import Services, history_from_openai

__all__ = ["Services", "history_from_openai"]
