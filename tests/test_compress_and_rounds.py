from types import SimpleNamespace

import pytest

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


def test_gather_excludes_sources_already_held_by_key(monkeypatch):
    held = [research.ResearchSource(n=1, title="SCOPE: Readback Monitoring with Lightweight LLMs", url="http://arxiv.org/abs/2605.29543v2", kind="arxiv", excerpt="x")]
    web = [
        Item(title="SCOPE: Readback Monitoring with Lightweight LLMs", url="https://arxiv.org/abs/2605.29543v1", source="web"),  # same paper, other URL form
        Item(title="SCOPE: Readback Monitoring with Lightweight LLMs", url="https://example.org/mirror/scope", source="web"),  # same title elsewhere
        Item(title="Other", url="https://other", source="web"),
    ]
    monkeypatch.setattr(research, "search_web", lambda q, n=5: web)
    monkeypatch.setattr(research, "fetch_page", lambda url, client=None, cache=None, max_chars=0: fake_page(url))
    sources, notes = research.gather(["q"], use_arxiv=False, exclude=research.source_keys(held), start=2)
    assert [s.url for s in sources] == ["https://other"] and sources[0].n == 2 and notes == []


# ----------------------------------------------------------- web search backends

CERT_ERR = "RequestError('error sending request for url (https://html.duckduckgo.com/html/?q=a+b&l=us-en) > invalid peer certificate: hostname mismatch')"


def test_search_web_falls_back_across_backends(monkeypatch):
    monkeypatch.delenv(research.WEB_BACKENDS_ENV, raising=False)
    calls = []

    def fake(query, n, backend):
        calls.append(backend)
        if backend in ("auto", "google"):
            raise RuntimeError(CERT_ERR)
        return [{"title": "T", "href": "https://x", "body": "b"}, {"title": "no url"}]

    monkeypatch.setattr(research, "_ddgs_text", fake)
    items = research.search_web("a b")
    assert [i.url for i in items] == ["https://x"] and items[0].source == "web" and calls == ["auto", "google", "yahoo"]

    def boom(query, n, backend):
        raise RuntimeError(CERT_ERR)

    monkeypatch.setenv(research.WEB_BACKENDS_ENV, "google, auto")
    monkeypatch.setattr(research, "_ddgs_text", boom)
    with pytest.raises(research.WebSearchError) as info:
        research.search_web("a b")
    msg = str(info.value)
    assert msg.startswith("google: RequestError") and "auto: RequestError" in msg
    assert "?q=…" in msg and "a+b" not in msg  # the query is not echoed back
    assert "AGENTKIT_SEARCH_BACKENDS=google,yahoo" in msg  # the certificate hint

    monkeypatch.setattr(research, "_ddgs_text", lambda q, n, b: [])
    assert research.search_web("a b") == []  # every backend answered, none had results: no error


def test_gather_notes_web_failure(monkeypatch):
    def failing(q, n=5):
        raise research.WebSearchError("google: invalid peer certificate")

    monkeypatch.setattr(research, "search_web", failing)
    sources, notes = research.gather(["q1"], use_arxiv=False)
    assert sources == [] and notes == ["web search failed for 'q1': google: invalid peer certificate"]


def test_search_web_tool_reports_failure(monkeypatch):
    import agentkit.tools  # noqa: F401  registers the tools
    import agentkit.tools.web as web_tools
    from agentkit.harness.registry import default_registry

    def failing(q, n):
        raise research.WebSearchError("all down")

    monkeypatch.setattr(web_tools, "_search_web", failing)
    res = default_registry.call("search_web", {"query": "x"})
    assert res.content == "Web search failed: all down"
    monkeypatch.setattr(web_tools, "_search_web", lambda q, n: [])
    assert default_registry.call("search_web", {"query": "x"}).content == "No results; try other or fewer terms."
