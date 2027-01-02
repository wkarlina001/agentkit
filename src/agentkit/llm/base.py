"""Provider-agnostic message, tool and response types.

Every adapter converts to and from these types, so the harness never touches
a vendor SDK object. Switching providers is a config change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

Role = Literal["user", "assistant", "tool"]


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)  # assistant only
    tool_call_id: str | None = None  # tool role only
    name: str | None = None  # tool role: which tool produced this
    is_error: bool = False  # tool role: the tool failed
    # Provider-native payload for exact replay (e.g. Anthropic thinking blocks).
    # Tagged with {"provider": ...}; an adapter ignores another provider's raw.
    raw: dict[str, Any] | None = None


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema for the arguments object
    read_only: bool = False  # safe to run in parallel with other read-only tools
    requires_confirmation: bool = False  # ask a human before running
    untrusted: bool = False  # returns content from outside the conversation: files, pages, search results, command output


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens

    def as_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
        }


@dataclass
class Response:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    # Normalised: end_turn | tool_use | max_tokens | refusal | <provider-specific>
    stop_reason: str
    model: str = ""
    raw: dict[str, Any] | None = None


@dataclass
class Capabilities:
    native_tools: bool = True  # server-side function calling; else the text parser is used
    json_schema: bool = False
    vision: bool = False
    context_window: int = 32_768
    input_cost_per_mtok: float = 0.0
    output_cost_per_mtok: float = 0.0

    def estimate_cost(self, usage: Usage) -> float:
        # Cache reads are billed at roughly a tenth of the input price.
        billed_in = usage.input_tokens + usage.cache_write_tokens * 1.25 + usage.cache_read_tokens * 0.1
        return (
            billed_in * self.input_cost_per_mtok + usage.output_tokens * self.output_cost_per_mtok
        ) / 1_000_000


@runtime_checkable
class Provider(Protocol):
    name: str
    model: str
    capabilities: Capabilities

    def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int | None = None,
        effort: str | None = None,  # none | low | medium | high; overrides the profile for one call
        json_schema: dict[str, Any] | None = None,  # constrain the reply to this JSON schema when the server can
    ) -> Response: ...
