"""Conversation compaction: when the history nears the model's window, the older part is
replaced by a model-written summary and the recent part is kept verbatim.

The cut never separates a tool call from its result, and replayed messages lose their
provider-native `raw` payload so no stale thinking block is sent after the edit.
"""

from __future__ import annotations

import json
from dataclasses import replace

from ..llm.base import Message, Provider, Usage

SUMMARY_SYSTEM = """You compress the earlier part of a conversation between a user and a tool-using assistant,
for the assistant that will continue it. Keep, in this order: the user's goal and constraints;
facts established so far (numbers, names, file paths, column names, URLs) exactly as written;
what has been tried and the outcome, including failures; what is still open. Plain text, at most
250 words. No preamble."""


def estimate_tokens(messages: list[Message]) -> int:
    """Rough count: about four characters per token plus overhead per message and tool call."""
    n = 0
    for m in messages:
        n += len(m.content or "") // 4 + 8
        for c in m.tool_calls:
            n += len(json.dumps(c.args, ensure_ascii=False)) // 4 + len(c.name) // 4 + 8
    return n


def is_boundary(m: Message) -> bool:
    """A message the kept tail may start at: a real user turn or an assistant turn, never a tool result."""
    if m.role == "assistant":
        return True
    return m.role == "user" and m.tool_call_id is None and not (m.content or "").startswith("[tool result:")


def find_cut(messages: list[Message], keep_tokens: int) -> int:
    """Index where the kept tail starts: the earliest boundary whose tail still fits keep_tokens."""
    cut = len(messages)
    running = 0
    for i in range(len(messages) - 1, 0, -1):
        m = messages[i]
        running += len(m.content or "") // 4 + 8 + sum(len(json.dumps(c.args)) // 4 for c in m.tool_calls)
        if running > keep_tokens:
            break
        if is_boundary(m):
            cut = i
    return cut


def render_transcript(messages: list[Message], clip: int = 500) -> str:
    lines = []
    for m in messages:
        if m.role == "user":
            lines.append(f"USER: {_clip(m.content, clip)}")
        elif m.role == "assistant":
            calls = "".join(f"\n  → {c.name}({_clip(json.dumps(c.args, ensure_ascii=False), 200)})" for c in m.tool_calls)
            lines.append(f"ASSISTANT: {_clip(m.content, clip)}{calls}")
        else:
            lines.append(f"TOOL {m.name or ''}{' (error)' if m.is_error else ''}: {_clip(m.content, clip)}")
    return "\n".join(lines)


def compact_messages(
    messages: list[Message],
    provider: Provider,
    *,
    keep_tokens: int,
    effort: str | None = "none",
) -> tuple[list[Message], str, Usage]:
    """Return (compacted messages, summary, usage). Unchanged when nothing can be folded."""
    cut = find_cut(messages, keep_tokens)
    if cut <= 1:
        return messages, "", Usage()
    head, tail = messages[:cut], messages[cut:]
    first_task = next((m.content for m in head if m.role == "user" and is_boundary(m)), "")
    transcript = render_transcript(head)
    resp = provider.complete(
        system=SUMMARY_SYSTEM,
        messages=[Message(role="user", content=f"Conversation so far:\n\n{transcript}\n\nWrite the compressed version.")],
        effort=effort,
        max_tokens=600,
    )
    summary = (resp.text or "").strip() or "(summary unavailable)"
    opener = Message(
        role="user",
        content=(
            f"{_clip(first_task, 1500)}\n\n"
            f"[Earlier conversation, compacted]\n{summary}\n[End of compacted part; the exchange continues below]"
        ),
    )
    new_tail = [replace(m, raw=None) for m in tail]
    if new_tail and new_tail[0].role == "user":
        # Merge so the model never sees two user turns in a row.
        new_tail[0] = replace(new_tail[0], content=opener.content + "\n\n" + (new_tail[0].content or ""))
        return new_tail, summary, resp.usage
    return [opener, *new_tail], summary, resp.usage


def _clip(text: str, n: int) -> str:
    text = text or ""
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"
