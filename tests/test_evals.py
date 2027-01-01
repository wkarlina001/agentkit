import json
from pathlib import Path

import yaml

from agentkit.config import AgentConfig
from agentkit.evals.agents import (
    AgentCase,
    check_case,
    load_suite,
    run_agent_case,
    run_agent_suite,
    save_agent_report,
    summarize_agent_results,
)
from agentkit.evals.matrix import Cell, MatrixReport, discover_suites, render_matrix, save_matrix
from agentkit.evals.triage_eval import load_triage_cases, run_triage_eval, summarize_triage
from agentkit.harness.registry import ToolRegistry
from agentkit.llm.base import Capabilities, Response, ToolCall, Usage
from agentkit.watch.config import Topic


class FakeProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.capabilities = Capabilities(input_cost_per_mtok=1.0, output_cost_per_mtok=2.0)

    def complete(self, *, system, messages, tools=None, max_tokens=None, effort=None, json_schema=None):
        r = self.scripted.pop(0)
        return r() if callable(r) else r


def registry_with_ping() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.tool(read_only=True)
    def ping(message: str = "pong") -> str:
        """Echo."""
        return f"ping ok: {message}"

    @reg.tool(requires_confirmation=True)
    def write_it(text: str) -> str:
        """Needs approval."""
        return f"wrote {text}"

    return reg


def agent(**kw) -> AgentConfig:
    base = {"name": "assistant", "system": "Be brief.", "tools": ["ping", "write_it"], "max_steps": 4}
    base.update(kw)
    return AgentConfig(**base)


def test_check_case_rules():
    case = AgentCase(
        name="x", input="", expect_tools=["ping"], expect_contains=["Hello"], expect_any=["a", "b"], expect_not_contains=["error"],
        expect_regex=r"\d+", max_steps=2,
    )
    ok = check_case(case, "hello 42 b", ["ping"], 2)
    assert all(ok.values()) and set(ok) == {"tools", "contains", "any", "not_contains", "regex", "max_steps", "answered"}
    bad = check_case(case, "Error: no", [], 3)
    assert bad["tools"] is False and bad["contains"] is False and bad["not_contains"] is False and bad["regex"] is False and bad["max_steps"] is False
    no_tools = check_case(AgentCase(name="n", input="", expect_no_tools=True), "51", [], 1)
    assert no_tools == {"no_tools": True, "answered": True}
    assert check_case(AgentCase(name="n", input="", expect_no_tools=True), "", ["ping"], 1) == {"no_tools": False, "answered": False}


def test_load_suite(tmp_path):
    p = tmp_path / "cases.yaml"
    p.write_text(yaml.safe_dump({"agent": "task-runner", "max_wall_seconds": 12, "cases": [{"name": "a", "input": "hi", "expect_tools": ["ping"], "network": True}]}))
    s = load_suite(p, "my-suite")
    assert s.agent == "task-runner" and s.max_wall_seconds == 12 and s.cases[0].network and s.cases[0].expect_tools == ["ping"]
    q = tmp_path / "bare.yaml"
    q.write_text(yaml.safe_dump({"cases": []}))
    assert load_suite(q, "assistant").agent == "assistant"


def test_run_agent_case_pass_fail_and_gate():
    reg = registry_with_ping()
    usage = Usage(input_tokens=100, output_tokens=10)
    provider = FakeProvider(
        [
            Response("", [ToolCall(id="1", name="ping", args={"message": "hello eval"})], usage, "tool_use"),
            Response("It returned: ping ok: hello eval", [], usage, "end_turn"),
        ]
    )
    case = AgentCase(name="ping", input="ping it", expect_tools=["ping"], expect_contains=["hello eval"], max_steps=3)
    res = run_agent_case(case, agent(), provider, reg)
    assert res.passed and res.tools_called == ["ping"] and res.steps == 2 and res.usage["input_tokens"] == 200 and res.cost_usd > 0

    # a gated tool is refused in an unattended run unless the case auto-approves it
    provider = FakeProvider(
        [
            Response("", [ToolCall(id="1", name="write_it", args={"text": "x"})], usage, "tool_use"),
            Response("Done: wrote x", [], usage, "end_turn"),
        ]
    )
    gated = AgentCase(name="w", input="write", expect_tools=["write_it"], expect_contains=["wrote x"], auto_approve=True)
    assert run_agent_case(gated, agent(), provider, reg).passed

    provider = FakeProvider(
        [
            Response("", [ToolCall(id="1", name="write_it", args={"text": "x"})], usage, "tool_use"),
            Response("I could not write: confirmation required", [], usage, "end_turn"),
        ]
    )
    refused = run_agent_case(AgentCase(name="w", input="write", expect_contains=["wrote x"]), agent(), provider, reg)
    assert not refused.passed and refused.checks["contains"] is False

    # a crashing provider becomes a failed case, not an exception
    def boom():
        raise RuntimeError("connection refused")

    crashed = run_agent_case(AgentCase(name="c", input="x"), agent(), FakeProvider([boom]), reg)
    assert not crashed.passed and "connection refused" in crashed.error and crashed.checks == {"ran": False}


def test_run_agent_suite_offline_skip_summary_and_report(tmp_path):
    root = tmp_path
    (root / "config" / "agents").mkdir(parents=True)
    (root / "config" / "agents" / "assistant.yaml").write_text(yaml.safe_dump({"name": "assistant", "system": "Be brief.", "tools": ["ping"], "max_steps": 3}))
    cases = tmp_path / "cases.yaml"
    cases.write_text(
        yaml.safe_dump(
            {
                "agent": "assistant",
                "cases": [
                    {"name": "direct", "input": "2+2?", "expect_no_tools": True, "expect_contains": ["4"]},
                    {"name": "net", "input": "fetch", "network": True, "expect_tools": ["ping"]},
                ],
            }
        )
    )
    suite = load_suite(cases, "assistant")
    usage = Usage(input_tokens=10, output_tokens=5)
    provider = FakeProvider([Response("4", [], usage, "end_turn")])
    seen = []
    results = run_agent_suite(suite, root, provider, registry_with_ping(), offline=True, on_case=seen.append)
    assert [r.name for r in results] == ["direct", "net"] and results[0].passed and results[1].skipped and len(seen) == 2
    summary = summarize_agent_results(results)
    assert summary["n"] == 1 and summary["skipped"] == 1 and summary["pass_rate"] == 1.0 and summary["input_tokens"] == 10
    report = save_agent_report(root, "assistant", "fake", results, summary)
    data = json.loads(report.read_text())
    assert data["summary"]["pass_rate"] == 1.0 and data["results"][1]["skipped"] is True and report.parent == root / "evals" / "reports"


def test_triage_eval_scores_against_ranges(tmp_path):
    p = tmp_path / "cases.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "batch_size": 10,
                "items": [
                    {"title": "LLM agents for ATC", "summary": "x", "source": "arxiv", "expect": [7, 10]},
                    {"title": "Cabin crew strike", "summary": "y", "source": "rss", "expect": [0, 3]},
                    {"title": "Unscored item", "summary": "z", "source": "rss", "expect": [0, 3]},
                ],
            }
        )
    )
    batch, cases = load_triage_cases(p)
    assert batch == 10 and len(cases) == 3 and cases[0].expect == (7, 10) and cases[0].item.source == "arxiv"
    reply = json.dumps({"ratings": [{"n": 1, "score": 9, "topic": "agents", "why": "on topic"}, {"n": 2, "score": 6, "topic": "none", "why": "news"}]})
    provider = FakeProvider([Response(reply, [], Usage(input_tokens=500, output_tokens=50), "end_turn")])
    results, usage, seconds = run_triage_eval(cases, [Topic(id="agents", name="Agents")], "profile", provider, batch_size=10)
    assert [r.passed for r in results] == [True, False, False] and results[1].score == 6 and results[2].score is None
    summary = summarize_triage(results, usage, seconds)
    assert summary["n"] == 3 and summary["pass_rate"] == round(1 / 3, 3) and summary["unscored"] == 1 and summary["mean_out_of_range"] == 1.5
    assert summary["input_tokens"] == 500


def test_matrix_render_and_save(tmp_path):
    report = MatrixReport(created="2027-01-01T00:00:00", suites=["assistant", "triage"], profiles=["local-agent", "claude"], seconds=12.3)
    report.cells = [
        Cell(suite="assistant", profile="local-agent", model="qwen3:8b", n=4, pass_rate=0.75, mean_seconds=30.2, detail="mean steps 2.0"),
        Cell(suite="assistant", profile="claude", model="claude-opus-5-6", n=4, pass_rate=1.0, mean_seconds=8.0, cost_usd=0.0123, input_tokens=4000, output_tokens=300),
        Cell(suite="triage", profile="local-agent", model="qwen3:8b", n=12, pass_rate=0.833, mean_seconds=2.5),
        Cell(suite="triage", profile="claude", model="claude-opus-5-6", error="ConfigError: no key"),
    ]
    md = render_matrix(report)
    assert "| suite | local-agent | claude |" in md
    assert "| assistant | **75%** · 30s | **100%** · 8s · $0.012 |" in md
    assert "| triage | **83%** · 2s | error: ConfigError: no key |" in md
    assert "- assistant × claude (claude-opus-5-6): 4 cases, pass 100% · in 4,000 / out 300" in md
    assert report.cell("triage", "claude").error and report.cell("nope", "x") is None
    md_path, js_path = save_matrix(tmp_path, report)
    assert md_path.name.endswith("-matrix.md") and json.loads(js_path.read_text())["cells"][0]["pass_rate"] == 0.75


def test_discover_suites(tmp_path):
    (tmp_path / "evals" / "doc-qa").mkdir(parents=True)
    (tmp_path / "evals" / "doc-qa" / "questions.yaml").write_text("k: 6\nquestions: []\n")
    (tmp_path / "evals" / "assistant").mkdir()
    (tmp_path / "evals" / "assistant" / "cases.yaml").write_text("cases: []\n")
    (tmp_path / "evals" / "reports").mkdir()
    (tmp_path / "evals" / "data").mkdir()
    assert discover_suites(tmp_path) == ["assistant", "doc-qa"]
    assert discover_suites(tmp_path / "missing") == []


def test_repo_suites_parse():
    root = Path(__file__).resolve().parents[1]
    names = discover_suites(root)
    assert {"assistant", "task-runner", "dataset-firstlook", "triage", "doc-qa"} <= set(names)
    for name in names:
        folder = root / "evals" / name
        if name == "doc-qa":
            continue
        if name == "triage":
            _, cases = load_triage_cases(folder / "cases.yaml")
        else:
            cases = load_suite(folder / "cases.yaml", name).cases
        assert cases, name
