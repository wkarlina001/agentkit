from agentkit.config import AgentConfig
from agentkit.harness.loop import run_agent
from agentkit.harness.registry import ToolRegistry
from agentkit.llm.base import Capabilities, Message, Response, ToolCall, ToolSpec, Usage


class FakeProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self, scripted: list[Response], native: bool = True):
        self.scripted = list(scripted)
        self.calls: list[tuple[str, list[Message], list[ToolSpec] | None]] = []
        self.capabilities = Capabilities(native_tools=native, input_cost_per_mtok=1.0, output_cost_per_mtok=2.0)

    def complete(self, *, system, messages, tools=None, max_tokens=None):
        self.calls.append((system, list(messages), tools))
        return self.scripted.pop(0)


def registry_with_ping() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.tool(read_only=True)
    def ping(message: str = "pong") -> str:
        """Echo."""
        return f"ping ok: {message}"

    @reg.tool(requires_confirmation=True)
    def dangerous() -> str:
        """Needs approval."""
        return "did it"

    return reg


AGENT = AgentConfig(name="t", system="You are a test agent.", tools=["ping", "dangerous"], max_steps=5)


def test_native_tool_loop():
    provider = FakeProvider(
        [
            Response(
                text="",
                tool_calls=[ToolCall(id="c1", name="ping", args={"message": "hi"})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_use",
                raw={"provider": "fake"},
            ),
            Response(text="Ping said hi.", tool_calls=[], usage=Usage(input_tokens=20, output_tokens=5), stop_reason="end_turn"),
        ]
    )
    result = run_agent(AGENT, provider, registry_with_ping(), "ping please", memory_profile="likes tea")

    assert result.text == "Ping said hi."
    assert result.steps == 2
    assert result.stop_reason == "end_turn"
    assert result.usage.input_tokens == 30 and result.usage.output_tokens == 10
    assert abs(result.cost_usd - (30 * 1.0 + 10 * 2.0) / 1e6) < 1e-12

    # system prompt carries memory and no text-tool instructions in native mode
    system, _, tools = provider.calls[0]
    assert "likes tea" in system and "## Tools" not in system
    assert [t.name for t in tools] == ["ping", "dangerous"]

    # second call saw the tool result as a tool-role message
    _, msgs, _ = provider.calls[1]
    roles = [m.role for m in msgs]
    assert roles == ["user", "assistant", "tool"]
    assert msgs[2].tool_call_id == "c1" and msgs[2].content == "ping ok: hi"
    assert msgs[1].raw == {"provider": "fake"}


def test_text_parsed_tool_loop():
    provider = FakeProvider(
        [
            Response(
                text='```json\n{"tool": "ping", "args": {"message": "yo"}}\n```',
                tool_calls=[],
                usage=Usage(),
                stop_reason="end_turn",
            ),
            Response(text="Done: yo", tool_calls=[], usage=Usage(), stop_reason="end_turn"),
        ],
        native=False,
    )
    result = run_agent(AGENT, provider, registry_with_ping(), "go")

    assert result.text == "Done: yo"
    system, _, tools = provider.calls[0]
    assert tools is None and "## Tools" in system and "- ping:" in system
    _, msgs, _ = provider.calls[1]
    assert [m.role for m in msgs] == ["user", "assistant", "user"]
    assert msgs[2].content.startswith("[tool result: ping]\nping ok: yo")


def test_unknown_tool_is_reported_not_raised():
    provider = FakeProvider(
        [
            Response(text="", tool_calls=[ToolCall(id="x", name="nope", args={})], usage=Usage(), stop_reason="tool_use"),
            Response(text="ok", tool_calls=[], usage=Usage(), stop_reason="end_turn"),
        ]
    )
    result = run_agent(AGENT, provider, registry_with_ping(), "hi")
    _, msgs, _ = provider.calls[1]
    assert msgs[2].is_error and "Unknown tool" in msgs[2].content
    assert result.text == "ok"


def test_confirmation_gate():
    def scripted():
        return [
            Response(text="", tool_calls=[ToolCall(id="d", name="dangerous", args={})], usage=Usage(), stop_reason="tool_use"),
            Response(text="fin", tool_calls=[], usage=Usage(), stop_reason="end_turn"),
        ]

    reg = registry_with_ping()
    # no approver available: refused
    p = FakeProvider(scripted())
    run_agent(AGENT, p, reg, "do it")
    assert "no approver" in p.calls[1][1][2].content

    # approver says no
    p = FakeProvider(scripted())
    run_agent(AGENT, p, reg, "do it", confirm=lambda call: False)
    assert "declined" in p.calls[1][1][2].content

    # approver says yes
    p = FakeProvider(scripted())
    run_agent(AGENT, p, reg, "do it", confirm=lambda call: True)
    assert p.calls[1][1][2].content == "did it"


def test_max_steps_budget():
    always_tool = Response(text="", tool_calls=[ToolCall(id="c", name="ping", args={})], usage=Usage(), stop_reason="tool_use")
    provider = FakeProvider([always_tool] * 5)
    result = run_agent(AGENT, provider, registry_with_ping(), "loop")
    assert result.steps == 5
    assert result.stop_reason == "tool_use"
    assert len(provider.calls) == 5
