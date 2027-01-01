from types import SimpleNamespace

from agentkit.config import AgentConfig
from agentkit.harness.compress import clip_head_tail, compress_tool_result
from agentkit.harness.loop import run_agent
from agentkit.harness.registry import ToolRegistry
from agentkit.llm.base import Capabilities, Message, Response, ToolCall, Usage
from agentkit.watch import research
from agentkit.watch.items import Item


class Prov:
    name = "fake"
    model = "fake-1"

    def __init__(self, router):
        self.router = router
        self.calls = []
        self.capabilities = Capabilities(native_tools=True, context_window=16384)

    def complete(self, *, system, messages, tools=None, max_tokens=None, effort=None, json_schema=None):
        self.calls.append({"system": system, "user": messages[-1].content, "schema": (json_schema or {}).get("title")})
        out = self.router(system, messages[-1].content, len(self.calls))
        if isinstance(out, Response):
            return out
        return Response(text=out, tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn")


# ------------------------------------------------------------------ compress


def test_clip_head_tail():
    text = "A" * 700 + "B" * 300
    out = clip_head_tail(text, 100)
    assert out.startswith("A" * 70) and out.endswith("B" * 30) and "900 characters omitted" in out
    assert clip_head_tail("short", 100) == "short"


def test_compress_tool_result_model_and_fallback():
    prov = Prov(lambda s, u, n: "Relevant: rows=612, sep=';'. Also in the output: column list and dtypes.")
    text, usage, method = compress_tool_result("read_file", "x" * 20_000, "how many rows and what separator?", prov, max_chars=1000)
    assert method == "model" and text.startswith("[read_file output was 20,000 characters") and "rows=612" in text and usage.input_tokens == 10
    assert "how many rows" in prov.calls[0]["user"] and "20,000 characters" in prov.calls[0]["user"]
    small, _, m = compress_tool_result("t", "tiny", "q", prov, max_chars=1000)
    assert small == "tiny" and m == ""

    def boom(s, u, n):
        raise RuntimeError("model down")

    text, _, method = compress_tool_result("t", "y" * 5000, "q", Prov(boom), max_chars=1000)
    assert method == "clip" and "characters omitted" in text and len(text) < 1200
    text, _, method = compress_tool_result("t", "z" * 5000, "q", Prov(lambda s, u, n: "ok"), max_chars=1000)  # too short to trust
    assert method == "clip"


def test_loop_compresses_big_tool_results():
    reg = ToolRegistry()

    @reg.tool(read_only=True)
    def dump() -> str:
        """Return a lot."""
        return "row\n" * 5000

    def router(system, user, n):
        if system.startswith("You shorten"):
            return "rows 1 to 5000, all 'row'. Also in the output: nothing else of note."
        if n == 1:
            return Response(text="", tool_calls=[ToolCall(id="1", name="dump", args={})], usage=Usage(), stop_reason="tool_use")
        return "There are 5000 rows."

    agent = AgentConfig(name="t", system="x", tools=["dump"], max_tool_result_chars=1000)
    prov = Prov(router)
    events = []
    res = run_agent(agent, prov, reg, "How many rows does dump return?", on_event=lambda k, p: events.append((k, p)))
    assert res.tool_compressions == 1 and res.text == "There are 5000 rows."
    tool_msg = next(m for m in res.messages if m.role == "tool")
    assert tool_msg.content.startswith("[dump output was 20,000 characters") and len(tool_msg.content) < 400
    assert any(k == "compress_tool" and p["method"] == "model" for k, p in events)
    # disabled per agent
    prov2 = Prov(router)
    res2 = run_agent(AgentConfig(name="t", system="x", tools=["dump"], max_tool_result_chars=0), prov2, reg, "How many rows does dump return?")
    assert res2.tool_compressions == 0 and len(next(m for m in res2.messages if m.role == "tool").content) == 20_000


# -------------------------------------------------------------- research rounds


def fake_page(url):
    return SimpleNamespace(ok=lambda: True, text=f"content of {url} " * 20, title=f"Title {url[-1]}", error=None, from_cache=False)


def test_deep_research_rounds_add_sources_for_gaps(monkeypatch):
    web = {
        "q1": [Item(title="A", url="https://a", source="web"), Item(title="B", url="https://b", source="web")],
        "q2": [],
        "q3": [Item(title="C", url="https://c", source="web"), Item(title="A again", url="https://a", source="web")],
    }
    monkeypatch.setattr(research, "search_web", lambda q, n=5: web.get(q, []))
    monkeypatch.setattr(research, "search_arxiv", lambda q, n=5, days=3650: [])
    monkeypatch.setattr(research, "fetch_page", lambda url, client=None, cache=None, max_chars=0: fake_page(url))

    reviews = iter(['{"gaps": ["no recent deployments covered"], "queries": ["q3"]}', '{"gaps": [], "queries": []}'])

    def router(system, user, n):
        if system.startswith("You plan web research"):
            return '["q1", "q2"]'
        if system.startswith("You review research"):
            return next(reviews)
        if system.startswith("You write a research brief"):
            return "## Summary\nA and C agree [1][3].\n## Findings\n- B adds detail [2]\n## Confidence and gaps\nFine."
        raise AssertionError(system[:40])

    prov = Prov(router)
    res = research.deep_research("What is new?", prov, save=False, rounds=3)
    assert [s.url for s in res.sources] == ["https://a", "https://b", "https://c"] and [s.n for s in res.sources] == [1, 2, 3]
    assert res.queries == ["q1", "q2", "q3"] and res.gaps == ["no recent deployments covered"] and res.rounds == 2  # the second review said enough
    assert sorted(res.cited) == [1, 2, 3] and res.dropped == []
    md = res.markdown()
    assert "· 2 rounds ·" in md and "Gaps pursued after the first round: no recent deployments covered" in md and "[3] [Title c](https://c)" in md
    assert [c["schema"] for c in prov.calls] == [None, "gaps", "gaps", None]
    # the review saw the first-round sources and the queries already run
    assert "Queries already run: q1; q2" in prov.calls[1]["user"] and "[2] Title b" in prov.calls[1]["user"]

    prov1 = Prov(router)
    one = research.deep_research("What is new?", prov1, save=False)
    assert one.rounds == 1 and one.gaps == [] and len(one.sources) == 2 and [c["schema"] for c in prov1.calls] == [None, None]
