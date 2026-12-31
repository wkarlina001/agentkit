"""Tool calling for models without native function calling.

The harness appends `render_tool_instructions()` to the system prompt and
runs `parse_tool_calls()` over each reply. The protocol is one fenced JSON
block per reply: {"tool": "<name>", "args": {...}}.
"""

from __future__ import annotations

import json
import re

from .base import ToolCall, ToolSpec

_FENCE_RE = re.compile(r"```(?:json|tool)?\s*(\{.*?\})\s*```", re.DOTALL)
_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def render_tool_instructions(tools: list[ToolSpec]) -> str:
    lines = [
        "## Tools",
        "You can call tools. To call one, reply with ONLY a fenced json block in this form:",
        "```json",
        '{"tool": "<name>", "args": {<arguments>}}',
        "```",
        "Make one call per reply. You will receive the result as a message starting with",
        "`[tool result: <name>]`; then answer the user or call another tool.",
        "If no tool is needed, answer directly without a json block.",
        "",
        "Available tools:",
    ]
    for t in tools:
        lines.append(f"- {t.name}: {t.description}")
        lines.append(f"  arguments schema: {json.dumps(t.parameters, separators=(',', ':'))}")
    return "\n".join(lines)


def parse_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Return (text without tool blocks, parsed tool calls)."""
    calls: list[ToolCall] = []
    spans: list[tuple[int, int]] = []
    for pattern in (_TAG_RE, _FENCE_RE):
        for match in pattern.finditer(text):
            try:
                obj = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict) or "tool" not in obj:
                continue
            args = obj.get("args") or obj.get("arguments") or {}
            if not isinstance(args, dict):
                args = {"value": args}
            calls.append(ToolCall(id=f"text_{len(calls)}", name=str(obj["tool"]), args=args))
            spans.append(match.span())
    if not calls:
        return text.strip(), []
    cleaned = text
    for start, end in sorted(spans, reverse=True):
        cleaned = cleaned[:start] + cleaned[end:]
    return cleaned.strip(), calls
