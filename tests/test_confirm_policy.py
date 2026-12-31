from agentkit.config import AgentConfig
from agentkit.harness.loop import needs_confirmation, run_agent
from agentkit.harness.registry import ToolRegistry
from agentkit.llm.base import Capabilities, Response, ToolCall, ToolSpec, Usage


class Fake:
    name = "fake"
    model = "fake"
    capabilities = Capabilities()

    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.calls = []

    def complete(self, *, system, messages, tools=None, max_tokens=None, effort=None, json_schema=None):
        self.calls.append(list(messages))
        return self.scripted.pop(0)


def make_registry() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.tool(requires_confirmation=True)
    def risky() -> str:
        """Needs approval by default."""
        return "risky done"

    @reg.tool(read_only=True)
    def safe() -> str:
        """Safe by default."""
        return "safe done"

    return reg


def script(name: str):
    return [
        Response("", [ToolCall("c", name, {})], Usage(), "tool_use"),
        Response("ok", [], Usage(), "end_turn"),
    ]


def test_needs_confirmation_rules():
    risky = ToolSpec("risky", "", {}, requires_confirmation=True)
    safe = ToolSpec("safe", "", {}, read_only=True)
    plain = AgentConfig(name="a", system="s")
    assert needs_confirmation(plain, risky) and not needs_confirmation(plain, safe)
    assert not needs_confirmation(AgentConfig(name="a", system="s", auto_approve=["risky"]), risky)
    assert needs_confirmation(AgentConfig(name="a", system="s", confirm=["safe"]), safe)
    # auto_approve wins over confirm
    both = AgentConfig(name="a", system="s", confirm=["safe"], auto_approve=["safe"])
    assert not needs_confirmation(both, safe)
    assert not needs_confirmation(plain, None)


def test_auto_approve_skips_the_gate():
    reg = make_registry()
    agent = AgentConfig(name="a", system="s", tools=["risky"], auto_approve=["risky"], max_steps=3)
    p = Fake(script("risky"))
    run_agent(agent, p, reg, "go")  # no confirmer given, yet the tool ran
    assert p.calls[1][-1].content == "risky done"


def test_confirm_list_forces_the_gate():
    reg = make_registry()
    agent = AgentConfig(name="a", system="s", tools=["safe"], confirm=["safe"], max_steps=3)
    p = Fake(script("safe"))
    run_agent(agent, p, reg, "go")
    assert "no approver" in p.calls[1][-1].content and p.calls[1][-1].is_error
    p2 = Fake(script("safe"))
    run_agent(agent, p2, reg, "go", confirm=lambda call: False)
    assert "declined" in p2.calls[1][-1].content


def test_raw_tool_registration_and_call():
    reg = ToolRegistry()
    seen = {}

    def fn(**kw):
        seen.update(kw)
        return {"got": kw}

    reg.register_raw(name="ext_do", description="desc", parameters={"properties": {"a": {"type": "integer"}}}, fn=fn, read_only=True)
    spec = reg.get("ext_do").spec
    assert spec.parameters["type"] == "object" and spec.read_only
    res = reg.call("ext_do", {"a": 1, "b": "x"})
    assert not res.is_error and seen == {"a": 1, "b": "x"} and '"got"' in res.content
    assert reg.call("ext_do", ["not", "a", "dict"]).is_error
    reg.unregister("ext_do")
    assert reg.get("ext_do") is None
