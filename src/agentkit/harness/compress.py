"""Question-aware compression of oversized tool results.

A 40 KB file read or a 200-row search result would eat a 16k-token window in one step. Above
a size limit the result is handed to the model (thinking off) with the user's request, and
what comes back is the part that matters to that request, verbatim where it counts, plus one
line on what else was there. If the model call fails, a head-and-tail clip is used instead.
"""

from __future__ import annotations

from ..llm.base import Message, Provider, Usage

COMPRESS_SYSTEM = """You shorten a tool's output for an assistant that is working on a user's request. Keep, verbatim,
everything relevant to the request: numbers, names, identifiers, file paths, column names, error
messages, code that answers the request. Keep tables as tables when they matter. Drop repetition,
boilerplate and parts unrelated to the request. At most {words} words. End with one line starting
"Also in the output:" that names what you left out, so the assistant can ask for it."""

DEFAULT_MAX_CHARS = 8000
TARGET_WORDS = 350


def clip_head_tail(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.7)
    tail = max_chars - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[… {omitted:,} characters omitted …]\n{text[-tail:]}"


def compress_tool_result(
    tool_name: str,
    content: str,
    user_input: str,
    provider: Provider,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    target_words: int = TARGET_WORDS,
    effort: str | None = "none",
) -> tuple[str, Usage, str]:
    """Return (possibly shortened content, usage, method) where method is '', 'model' or 'clip'."""
    if len(content) <= max_chars:
        return content, Usage(), ""
    # Hand the model at most a window's worth; the rest is summarised by its head and tail.
    source = clip_head_tail(content, max_chars * 4)
    user = f"User's request:\n{user_input[:1500]}\n\nOutput of tool `{tool_name}` ({len(content):,} characters):\n\n{source}\n\nShortened output:"
    try:
        resp = provider.complete(system=COMPRESS_SYSTEM.format(words=target_words), messages=[Message(role="user", content=user)], effort=effort, max_tokens=900)
        text = (resp.text or "").strip()
    except Exception:  # noqa: BLE001
        text = ""
    if len(text) < 40:
        return clip_head_tail(content, max_chars), Usage(), "clip"
    banner = f"[{tool_name} output was {len(content):,} characters; shortened to what bears on the request. Ask for a specific part if you need more.]\n"
    return banner + text, resp.usage, "model"
