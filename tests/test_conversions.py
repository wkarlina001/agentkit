"""Pure conversion tests for both adapters. No network."""

import json

from agentkit.llm.anthropic import to_anthropic_messages, to_anthropic_tool
from agentkit.llm.base import Message, ToolCall, ToolSpec
from agentkit.llm.openai_compat import strip_thinking, to_openai_messages, to_openai_tool

SPEC = ToolSpec(
    name="ping",
    description="Echo",
    parameters={"type": "object", "properties": {"message": {"type": "string"}}, "additionalProperties": False},
)

HISTORY = [
    Message(role="user", content="hi"),
    Message(
        role="assistant",
        content="",
        tool_calls=[ToolCall(id="a", name="ping", args={"message": "1"}), ToolCall(id="b", name="ping", args={"message": "2"})],
    ),
    Message(role="tool", content="ping ok: 1", tool_call_id="a", name="ping"),
    Message(role="tool", content="boom", tool_call_id="b", name="ping", is_error=True),
    Message(role="assistant", content="both done"),
]


def test_anthropic_groups_tool_results_into_one_user_message():
    out = to_anthropic_messages(HISTORY)
    assert [m["role"] for m in out] == ["user", "assistant", "user", "assistant"]
    assistant = out[1]["content"]
    assert [b["type"] for b in assistant] == ["tool_use", "tool_use"]
    results = out[2]["content"]
    assert len(results) == 2
    assert results[0] == {"type": "tool_result", "tool_use_id": "a", "content": "ping ok: 1"}
    assert results[1]["is_error"] is True
    assert out[3]["content"] == [{"type": "text", "text": "both done"}]


def test_anthropic_replays_raw_content_verbatim():
    raw_blocks = [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": "hello"}]
    msgs = [
        Message(role="user", content="hi"),
        Message(role="assistant", content="hello", raw={"provider": "anthropic", "content": raw_blocks}),
        Message(role="assistant", content="other", raw={"provider": "openai_compat", "message": {}}),
    ]
    out = to_anthropic_messages(msgs)
    assert out[1]["content"] == raw_blocks  # exact replay for this provider
    assert out[2]["content"] == [{"type": "text", "text": "other"}]  # another provider's raw is ignored


def test_anthropic_tool_shape():
    assert to_anthropic_tool(SPEC) == {"name": "ping", "description": "Echo", "input_schema": SPEC.parameters}


def test_openai_messages_shape():
    out = to_openai_messages(HISTORY)
    assert [m["role"] for m in out] == ["user", "assistant", "tool", "tool", "assistant"]
    calls = out[1]["tool_calls"]
    assert calls[0]["id"] == "a" and calls[0]["type"] == "function"
    assert json.loads(calls[0]["function"]["arguments"]) == {"message": "1"}
    assert out[2] == {"role": "tool", "tool_call_id": "a", "content": "ping ok: 1"}


def test_openai_tool_shape():
    assert to_openai_tool(SPEC)["function"]["parameters"] == SPEC.parameters


def test_strip_thinking():
    assert strip_thinking("<think>\nhmm\n</think>\nAnswer") == "Answer"
    assert strip_thinking("plain") == "plain"
