"""OpenAI-compatible chat adapter.

Covers Ollama, llama.cpp server, vLLM, LM Studio, OpenAI, Azure and most
company gateways: anything that speaks `POST /v1/chat/completions`.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from openai import BadRequestError, OpenAI

from ..config import ConfigError, ModelProfile
from .base import Capabilities, Message, Response, ToolCall, ToolSpec, Usage

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

_FINISH_MAP = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


class OpenAICompatProvider:
    name = "openai_compat"

    def __init__(self, profile: ModelProfile, client: OpenAI | None = None):
        if not profile.base_url:
            raise ConfigError(
                f"profile '{profile.name}' has no base_url "
                "(is the environment variable it references set?)"
            )
        if not profile.model:
            raise ConfigError(f"profile '{profile.name}' has no model")
        self.profile = profile
        self.model = profile.model
        api_key = os.environ.get(profile.api_key_env, "") if profile.api_key_env else ""
        # Local servers ignore the key but the client requires a non-empty one.
        self.client = client or OpenAI(base_url=profile.base_url, api_key=api_key or "not-needed")
        self.capabilities = Capabilities(
            native_tools=profile.native_tools,
            json_schema=False,
            vision=False,
            context_window=profile.context_window,
            input_cost_per_mtok=profile.input_cost_per_mtok,
            output_cost_per_mtok=profile.output_cost_per_mtok,
        )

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
            "messages": [{"role": "system", "content": system}, *to_openai_messages(messages)],
            "max_tokens": max_tokens or self.profile.max_tokens,
        }
        if tools and self.capabilities.native_tools:
            kwargs["tools"] = [to_openai_tool(t) for t in tools]
            kwargs["tool_choice"] = "auto"
        # Only sent when configured: Ollama maps "none" to thinking off for Qwen3-style
        # models, OpenAI reads low/medium/high; servers that reject the field get nothing.
        reasoning = effort or self.profile.effort
        if reasoning:
            kwargs["reasoning_effort"] = reasoning
        if json_schema is not None:
            # Grammar-constrained output (Ollama, vLLM, OpenAI). Small models that would
            # otherwise reason in prose produce clean JSON this way.
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": json_schema.get("title", "reply"), "schema": json_schema},
            }
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except BadRequestError:
            if "response_format" not in kwargs:
                raise
            kwargs.pop("response_format")  # server without structured outputs: ask nicely instead
            resp = self.client.chat.completions.create(**kwargs)
        return from_openai_response(resp)


# ------------------------------------------------------------------ conversions


def to_openai_tool(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "user":
            out.append({"role": "user", "content": m.content})
        elif m.role == "assistant":
            d: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                d["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.args)},
                    }
                    for tc in m.tool_calls
                ]
            out.append(d)
        elif m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
    return out


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks some local models emit inline."""
    return _THINK_RE.sub("", text).strip()


def from_openai_response(resp: Any) -> Response:
    choice = resp.choices[0]
    msg = choice.message
    text = strip_thinking(msg.content or "")
    finish = choice.finish_reason or "stop"
    stop_reason = _FINISH_MAP.get(finish, finish)

    tool_calls: list[ToolCall] = []
    # A truncated response may carry a half-written call; do not run it.
    if finish != "length":
        for i, tc in enumerate(msg.tool_calls or []):
            fn = tc.function
            raw_args = fn.arguments or "{}"
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    args = {"value": args}
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
            tool_calls.append(ToolCall(id=tc.id or f"call_{i}", name=fn.name, args=args))
    if tool_calls:
        stop_reason = "tool_use"  # some servers report "stop" alongside tool calls

    usage = Usage()
    if getattr(resp, "usage", None):
        usage = Usage(
            input_tokens=getattr(resp.usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(resp.usage, "completion_tokens", 0) or 0,
        )

    return Response(
        text=text,
        tool_calls=tool_calls,
        usage=usage,
        stop_reason=stop_reason,
        model=getattr(resp, "model", "") or "",
        raw={"provider": "openai_compat", "message": msg.model_dump(exclude_none=True, mode="json")},
    )
