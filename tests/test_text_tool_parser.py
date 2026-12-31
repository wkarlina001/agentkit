from agentkit.llm.base import ToolSpec
from agentkit.llm.text_tool_parser import parse_tool_calls, render_tool_instructions


def test_parse_fenced_json_call():
    text = 'Let me check.\n```json\n{"tool": "ping", "args": {"message": "hi"}}\n```\n'
    cleaned, calls = parse_tool_calls(text)
    assert cleaned == "Let me check."
    assert len(calls) == 1
    assert calls[0].name == "ping"
    assert calls[0].args == {"message": "hi"}


def test_parse_tool_call_tags_and_missing_args():
    text = '<tool_call>{"tool": "now"}</tool_call>'
    cleaned, calls = parse_tool_calls(text)
    assert cleaned == ""
    assert calls[0].name == "now"
    assert calls[0].args == {}


def test_ignores_non_tool_json():
    text = 'Here is data:\n```json\n{"a": 1}\n```'
    cleaned, calls = parse_tool_calls(text)
    assert calls == []
    assert cleaned == text.strip()


def test_render_lists_tools():
    spec = ToolSpec(name="ping", description="Health check", parameters={"type": "object", "properties": {}})
    rendered = render_tool_instructions([spec])
    assert "## Tools" in rendered
    assert "- ping: Health check" in rendered
