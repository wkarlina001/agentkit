"""Plan, verify and compaction in the agent loop, with a scripted provider."""

import json

from agentkit.config import AgentConfig
from agentkit.harness.compact import compact_messages, estimate_tokens, find_cut, is_boundary
from agentkit.harness.loop import run_agent
from agentkit.harness.registry import ToolRegistry
from agentkit.llm.base import Capabilities, Message, Response, ToolCall, Usage


class ScriptedProvider:
    """Answers plan/verify/summary calls by their system prompt, the main loop from a script."""

    name = "fake"
    model = "fake-1"

    def __init__(self, main: list[Response], *, plan=None, verify=None, summary="SUMMARY", context_window=32768):
        self.main = list(main)
        self.plan = plan
        self.verify = list(verify or [])
        self.summary = summary
        self.calls: list[dict] = []
        self.capabilities = Capabilities(native_tools=True, context_window=context_window)

    def complete(self, *, system, messages, tools=None, max_tokens=None, effort=None, json_schema=None):
        self.calls.append({"system": system, "messages": list(messages), "schema": (json_schema or {}).get("title"), "effort": effort})
        title = (json_schema or {}).get("title")
        if title == "plan":
            return Response(text=json.dumps(self.plan), tool_calls=[], usage=Usage(input_tokens=30, output_tokens=10), stop_reason="end_turn")
        if title == "verify":
            return Response(text=json.dumps(self.verify.pop(0)), tool_calls=[], usage=Usage(input_tokens=30, output_tokens=10), stop_reason="end_turn")
        if system.startswith("You compress"):
            return Response(text=self.summary, tool_calls=[], usage=Usage(input_tokens=30, output_tokens=10), stop_reason="end_turn")
        return self.main.pop(0)


def registry() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.tool(read_only=True)
    def lookup(key: str = "") -> str:
        """Look something up."""
        return f"value for {key}"

    return reg


def answer(text: str) -> Response:
    return Response(text=text, tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn")


def call(key: str) -> Response:
    return Response(text="", tool_calls=[ToolCall(id=f"c-{key}", name="lookup", args={"key": key})], usage=Usage(input_tokens=10, output_tokens=5), stop_reason="tool_use")


# ------------------------------------------------------------------------ plan


def test_plan_rides_in_the_first_user_turn_and_is_skipped_for_short_input():
    agent = AgentConfig(name="t", system="Test agent.", tools=["lookup"], plan=True)
    prov = ScriptedProvider([call("a"), answer("The value is a.")], plan={"steps": ["lookup a", "answer"]})
    request = "Look up the value of a for me, please and thank you"
    res = run_agent(agent, prov, registry(), request)
    assert res.plan == ["lookup a", "answer"] and prov.calls[0]["schema"] == "plan" and prov.calls[0]["effort"] == "none"
    # The plan call is one more turn of the same conversation: same system prompt, the request
    # first in its user message. The first real step shares that prefix and carries the plan.
    assert prov.calls[0]["system"] == prov.calls[1]["system"] and "Your plan" not in prov.calls[1]["system"]
    assert prov.calls[0]["messages"][-1].content.startswith(request + "\n\n")
    first = prov.calls[1]["messages"][-1].content
    assert first.startswith(request) and "## Plan for this request\n1. lookup a\n2. answer" in first
    assert res.text == "The value is a." and res.steps == 2 and res.usage.input_tokens == 50

    prov2 = ScriptedProvider([answer("hi")], plan={"steps": ["x"]})
    res2 = run_agent(agent, prov2, registry(), "hello there")
    assert res2.plan == [] and prov2.calls[0]["schema"] is None  # too short to plan


def test_unusable_plan_is_ignored():
    agent = AgentConfig(name="t", system="Test agent.", tools=["lookup"], plan=True)
    prov = ScriptedProvider([answer("ok then, here is an answer")], plan="not json at all")
    res = run_agent(agent, prov, registry(), "Look up the value of a for me, please and thank you")
    assert res.plan == [] and "Plan for this request" not in prov.calls[1]["messages"][-1].content


# ---------------------------------------------------------------------- verify


def test_verify_passes_first_time():
    agent = AgentConfig(name="t", system="Test agent.", tools=["lookup"], verify=True)
    prov = ScriptedProvider([call("a"), answer("The value is a.")], verify=[{"ok": True, "problems": []}])
    res = run_agent(agent, prov, registry(), "Look up a and report the value")
    assert res.verified is True and res.verify_problems == [] and res.steps == 2
    # Verify is asked in the conversation: same system prompt, the whole exchange, then the request.
    check = prov.calls[-1]
    assert check["schema"] == "verify" and check["system"] == prov.calls[0]["system"]
    assert "Tool calls made (1): lookup" in check["messages"][-1].content
    assert [m.role for m in check["messages"]] == ["user", "assistant", "tool", "assistant", "user"]


def test_verify_failure_triggers_one_corrective_retry():
    agent = AgentConfig(name="t", system="Test agent.", tools=["lookup"], verify=True, max_steps=3)
    prov = ScriptedProvider(
        [answer("It is probably 42."), call("a"), answer("The value is a (looked up).")],
        verify=[{"ok": False, "problems": ["no tool supplied the number"]}, {"ok": True, "problems": []}],
    )
    events = []
    res = run_agent(agent, prov, registry(), "Look up a and report the value", on_event=lambda k, p: events.append((k, p)))
    assert res.text == "The value is a (looked up)." and res.verified is True and res.steps == 3
    fix = next(m for m in res.messages if m.role == "user" and m.content.startswith("Before finishing"))
    assert "no tool supplied the number" in fix.content
    assert [p["ok"] for k, p in events if k == "verify"] == [False, True]
    assert res.tool_calls and res.tool_calls[0].name == "lookup"


def test_verify_fails_twice_is_reported_not_looped():
    agent = AgentConfig(name="t", system="Test agent.", tools=["lookup"], verify=True, max_steps=2)
    prov = ScriptedProvider(
        [answer("guess one"), answer("guess two")],
        verify=[{"ok": False, "problems": ["p1"]}, {"ok": False, "problems": ["p2"]}],
    )
    res = run_agent(agent, prov, registry(), "Look up a and report the value")
    assert res.text == "guess two" and res.verified is False and res.verify_problems == ["p2"] and res.steps == 2


def test_verify_is_skipped_when_agent_has_no_tools():
    agent = AgentConfig(name="t", system="Chat.", tools=[], verify=True)
    prov = ScriptedProvider([answer("hello")])
    res = run_agent(agent, prov, registry(), "Say hello to me please")
    assert res.verified is None and len(prov.calls) == 1


# ------------------------------------------------------------------ compaction


def test_find_cut_respects_tool_pairs():
    msgs = [
        Message(role="user", content="task"),
        Message(role="assistant", content="", tool_calls=[ToolCall(id="1", name="lookup", args={})]),
        Message(role="tool", content="r1", tool_call_id="1", name="lookup"),
        Message(role="assistant", content="done one"),
        Message(role="user", content="next question"),
        Message(role="assistant", content="", tool_calls=[ToolCall(id="2", name="lookup", args={})]),
        Message(role="tool", content="r2" * 50, tool_call_id="2", name="lookup"),
    ]
    assert [is_boundary(m) for m in msgs] == [True, True, False, True, True, True, False]
    assert find_cut(msgs, keep_tokens=10_000) == 1  # everything after the task fits
    cut = find_cut(msgs, keep_tokens=60)
    assert cut in (5, 4) and msgs[cut].role in ("user", "assistant")
    assert find_cut(msgs, keep_tokens=1) == len(msgs)  # nothing fits: no tail


def test_compact_messages_keeps_task_and_tail():
    msgs = [Message(role="user", content="Original task about flights")]
    for i in range(6):
        msgs.append(Message(role="assistant", content="", tool_calls=[ToolCall(id=str(i), name="lookup", args={"key": str(i)})]))
        msgs.append(Message(role="tool", content=f"result {i} " * 40, tool_call_id=str(i), name="lookup", raw={"x": 1}))
    prov = ScriptedProvider([], summary="Looked up 0 to 4; key facts: result 3 mattered.")
    out, summary, usage = compact_messages(msgs, prov, keep_tokens=150)
    assert summary.startswith("Looked up") and usage.input_tokens == 30
    assert out[0].role == "user" and out[0].content.startswith("Original task about flights") and "[Earlier conversation, compacted]" in out[0].content
    assert out[1].role == "assistant" and all(m.raw is None for m in out)
    assert estimate_tokens(out) < estimate_tokens(msgs)
    transcript = prov.calls[0]["messages"][0].content
    assert "USER: Original task about flights" in transcript and "→ lookup" in transcript
    same, s2, _ = compact_messages(msgs[:2], prov, keep_tokens=10_000)
    assert same is msgs[:2] or same == msgs[:2]
    assert s2 == ""


def test_loop_compacts_long_history():
    agent = AgentConfig(name="t", system="Test agent.", tools=["lookup"], compact_at_tokens=400)
    history = []
    for i in range(8):
        history.append(Message(role="user", content=f"question {i} " * 20))
        history.append(Message(role="assistant", content=f"answer {i} " * 20))
    prov = ScriptedProvider([answer("final")], summary="Eight earlier exchanges about questions 0 to 7.")
    events = []
    res = run_agent(agent, prov, registry(), "Final question, what did we cover?", history=history, on_event=lambda k, p: events.append(k))
    assert res.compactions == 1 and "compact" in events and res.text == "final"
    sent = prov.calls[-1]["messages"]
    assert len(sent) < len(history) + 1 and "[Earlier conversation, compacted]" in sent[0].content
    assert sent[-1].role == "user" and sent[-1].content.endswith("Final question, what did we cover?") or any("Final question" in m.content for m in sent)
    assert estimate_tokens(sent) <= 400
