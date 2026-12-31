"""Anthropic adapter. This is the only module allowed to import the `anthropic` SDK."""

from __future__ import annotations

from typing import Any

import anthropic

from ..config import ModelProfile
from .base import Capabilities, Message, Response, ToolCall, ToolSpec, Usage

_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_MAX_PAUSE_CONTINUATIONS = 3


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, profile: ModelProfile, client: anthropic.Anthropic | None = None):
        self.profile = profile
        self.model = profile.model
        # Zero-arg client resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN,
        # or an `ant auth login` profile.
        self.client = client or anthropic.Anthropic()
        self.capabilities = Capabilities(
            native_tools=True,
            json_schema=True,
            vision=True,
            context_window=profile.context_window,
            input_cost_per_mtok=profile.input_cost_per_mtok,
            output_cost_per_mtok=profile.output_cost_per_mtok,
        )
        # Server-side refusal fallback: "default" routes a policy decline to a
        # fallback model inside the same call. "none" disables it.
        fb = profile.extra.get("fallbacks", "default")
        self.fallbacks: Any = None if fb in (None, "none", False) else fb

    def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int | None = None,
        effort: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> Response:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or self.profile.max_tokens,
            # Static prefix (tools, then system) gets an explicit cache breakpoint.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": to_anthropic_messages(messages),
            "thinking": {"type": "adaptive"},
            # Top-level auto-caching also caches the conversation tail, so each
            # loop iteration re-reads the previous turns from cache.
            "cache_control": {"type": "ephemeral"},
        }
        chosen = effort or self.profile.effort
        output_config: dict[str, Any] = {}
        if chosen:
            # Thinking cannot be switched off on current Claude models; "none" means "cheapest".
            output_config["effort"] = "low" if chosen == "none" else chosen
        if json_schema is not None:
            # Structured outputs (untested here: no credentials on this machine).
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        if output_config:
            kwargs["output_config"] = output_config
        if tools:
            kwargs["tools"] = [to_anthropic_tool(t) for t in tools]

        if self.fallbacks is not None:
            kwargs["betas"] = [_FALLBACK_BETA]
            kwargs["fallbacks"] = self.fallbacks
            create = self.client.beta.messages.create
        else:
            create = self.client.messages.create

        resp = create(**kwargs)
        usage = _usage(resp)

        # pause_turn only occurs with server tools; continue the turn a few times.
        for _ in range(_MAX_PAUSE_CONTINUATIONS):
            if resp.stop_reason != "pause_turn":
                break
            kwargs["messages"] = [
                *kwargs["messages"],
                {"role": "assistant", "content": _dump_content(resp)},
            ]
            resp = create(**kwargs)
            usage.add(_usage(resp))

        return from_anthropic_response(resp, usage)


# ------------------------------------------------------------------ conversions


def to_anthropic_tool(tool: ToolSpec) -> dict[str, Any]:
    return {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}


def to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert harness messages to Messages API shape.

    Consecutive tool results are grouped into one user message, as the API
    expects for parallel tool calls. Assistant turns produced by this adapter
    are replayed verbatim from `raw` so thinking blocks stay intact.
    """
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if m.role == "user":
            out.append({"role": "user", "content": m.content})
        elif m.role == "assistant":
            if m.raw and m.raw.get("provider") == "anthropic" and m.raw.get("content"):
                out.append({"role": "assistant", "content": m.raw["content"]})
            else:
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.args})
                if not blocks:
                    blocks.append({"type": "text", "text": "(no content)"})
                out.append({"role": "assistant", "content": blocks})
        elif m.role == "tool":
            results: list[dict[str, Any]] = []
            while i < len(messages) and messages[i].role == "tool":
                t = messages[i]
                block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": t.tool_call_id,
                    "content": t.content,
                }
                if t.is_error:
                    block["is_error"] = True
                results.append(block)
                i += 1
            out.append({"role": "user", "content": results})
            continue
        i += 1
    return out


def _dump_content(resp: Any) -> list[dict[str, Any]]:
    return [block.model_dump(exclude_none=True, mode="json") for block in resp.content]


def _usage(resp: Any) -> Usage:
    u = resp.usage
    return Usage(
        input_tokens=getattr(u, "input_tokens", 0) or 0,
        output_tokens=getattr(u, "output_tokens", 0) or 0,
        cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
        cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
    )


def from_anthropic_response(resp: Any, usage: Usage | None = None) -> Response:
    text = "".join(b.text for b in resp.content if b.type == "text")
    stop_reason = resp.stop_reason or "end_turn"

    # Tool inputs are only guaranteed complete when the model stopped for tool use.
    tool_calls: list[ToolCall] = []
    if stop_reason == "tool_use":
        tool_calls = [
            ToolCall(id=b.id, name=b.name, args=dict(b.input or {}))
            for b in resp.content
            if b.type == "tool_use"
        ]

    if stop_reason == "refusal":
        details = getattr(resp, "stop_details", None)
        note = "[refused]"
        if details is not None:
            note = f"[refused: {getattr(details, 'category', None)}] {getattr(details, 'explanation', '') or ''}"
        text = f"{text}\n{note}".strip()

    return Response(
        text=text,
        tool_calls=tool_calls,
        usage=usage or _usage(resp),
        stop_reason=stop_reason,
        model=getattr(resp, "model", "") or "",
        raw={"provider": "anthropic", "content": _dump_content(resp)},
    )
