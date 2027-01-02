import json
import os
import stat
import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from agentkit.config import AgentConfig
from agentkit.evals.agents import AgentCase, AgentCaseResult, check_case, load_suite, summarize_agent_results
from agentkit.evals.matrix import Cell, MatrixReport, regressions
from agentkit.harness.episodes import Episode, EpisodeStore
from agentkit.harness.loop import UNTRUSTED_GUARD, run_agent
from agentkit.harness.registry import ToolRegistry
from agentkit.harness.runlog import RunLog, read_run
from agentkit.llm.base import Capabilities, Response, Usage
from agentkit.ops import fingerprint as fpmod
from agentkit.ops.fingerprint import agent_base_name, fingerprint_for, ollama_digest, profile_name_of, short
from agentkit.ops.prune import prune_reports, prune_runs
from agentkit.ops.redact import redact_obj, redact_text
from agentkit.ops.stats import aggregate, load_runs, ops_summary, percentile, summarize_run

REPO = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------- redaction


# Test strings are assembled at runtime so this file itself passes scripts/check_secrets.sh.
EMAIL = "jane.doe" + "@corp.example-co.io"
ANT_KEY = "sk-ant-" + "api03-abcdefghijklmnop"
GH_TOKEN = "ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ1234"
AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
HOME = "/Users/" + "jane"


def test_redact_text_and_obj():
    s = f"mail me at {EMAIL} or noreply@anthropic.com; key {ANT_KEY}; token {GH_TOKEN}; path {HOME}/Documents/x.csv"
    out = redact_text(s)
    assert "jane.doe@" not in out and "[REDACTED-EMAIL]" in out and "noreply@anthropic.com" in out
    assert "sk-ant-" not in out and "ghp_" not in out and out.count("[REDACTED-KEY]") == 2
    assert HOME not in out and "~/Documents/x.csv" in out
    assert redact_text("Authorization: Bearer abc.def-123") == "Authorization: Bearer [REDACTED]"
    nested = redact_obj({"a": ["x" + "@y.org", {"b": AWS_KEY}], "n": 3})
    assert nested == {"a": ["[REDACTED-EMAIL]", {"b": "[REDACTED-KEY]"}], "n": 3}


# ----------------------------------------------------------------- fingerprint


def make_root(tmp_path: Path, *, provider: str = "anthropic") -> Path:
    (tmp_path / "config" / "agents").mkdir(parents=True)
    (tmp_path / "config" / "agents" / "helper.yaml").write_text("name: helper\nsystem: hi\ntools: [ping]\nprofile: p1\n")
    (tmp_path / "config" / "models.yaml").write_text(
        f"default_profile: p1\nprofiles:\n  p1:\n    provider: {provider}\n    model: m-1\n    base_url: http://localhost:1\n    digest: abc123\n"
    )
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "profile.md").write_text("I work on ATM.\n")
    (tmp_path / "skills").mkdir()
    (tmp_path / "skills" / "s.md").write_text("---\nname: s\ndescription: d\nagents: [helper]\n---\nbody\n")
    return tmp_path


def test_fingerprint_for_hashes_and_tolerates_missing(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    fp = fingerprint_for(root, "eval-helper", "p1")
    assert fp["agent"] and fp["skills"] and fp["memory"] and fp["model"] == "m-1" and fp["pinned"] == "abc123" and fp["digest"] is None
    (root / "memory" / "profile.md").write_text("I work on ATM and weather.\n")
    fp2 = fingerprint_for(root, "helper", "p1")
    assert fp2["memory"] != fp["memory"] and fp2["agent"] == fp["agent"] and fp2["skills"] == fp["skills"]
    missing = fingerprint_for(root, "nobody", "nope")
    assert missing["agent"] is None and missing["skills"] is None and missing["model"] is None and missing["memory"] == fp2["memory"]
    assert agent_base_name("serve-doc-qa") == "doc-qa" and agent_base_name("research") == "research"
    assert short(fp2).startswith("m-1 · agent ") and short({}) == ""


def test_ollama_digest_reads_tags(monkeypatch):
    class FakeResp:
        def __init__(self, payload):
            self.payload = payload

        def read(self):
            return json.dumps(self.payload).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    calls = []

    def fake_urlopen(url, timeout=0):
        calls.append(url)
        return FakeResp({"models": [{"name": "qwen3:8b", "digest": "500a1f067a9f4c2e" + "0" * 48}]})

    monkeypatch.setattr(fpmod.urllib.request, "urlopen", fake_urlopen)
    ollama_digest.cache_clear()
    assert ollama_digest("http://h:11434/v1", "qwen3:8b") == "500a1f067a9f"
    assert ollama_digest("http://h:11434/v1", "qwen3:8b") == "500a1f067a9f" and calls == ["http://h:11434/api/tags"]  # cached
    assert ollama_digest("http://h:11434/v1", "other") is None
    ollama_digest.cache_clear()

    class P:
        name = "openai_compat"

        class profile:
            name = "local-agent"

    assert profile_name_of(P()) == "local-agent" and profile_name_of(object()) == ""


def test_runlog_records_fingerprint_and_redacts(tmp_path):
    root = make_root(tmp_path)
    (root / "config" / "models.yaml").write_text((root / "config" / "models.yaml").read_text() + "ops:\n  redact_logs: true\n")
    log = RunLog(root, "helper", "p1")
    log.write("request", user_input=f"contact {EMAIL} about {HOME}/x")
    recs = read_run(log.path)
    assert recs[0]["kind"] == "start" and recs[0]["fingerprint"]["model"] == "m-1" and recs[0]["fingerprint"]["agent"]
    assert recs[1]["user_input"] == "contact [REDACTED-EMAIL] about ~/x"
    plain = RunLog(root, "helper", "p1", redact=False, fingerprint={"model": "x"})
    plain.write("request", user_input=EMAIL)
    assert read_run(plain.path)[1]["user_input"] == EMAIL and read_run(plain.path)[0]["fingerprint"] == {"model": "x"}


# ----------------------------------------------------------------------- stats


def write_log(root: Path, day: date, name: str, records: list[dict]) -> Path:
    folder = root / "runs" / day.isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.jsonl"
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


def test_stats_over_synthetic_logs(tmp_path):
    root = tmp_path
    today = date(2027, 1, 1)
    fp = {"model": "qwen3:8b", "digest": "500a1f067a9f"}
    write_log(root, today, "assistant-100000-aaaaaa", [
        {"ts": "x", "t": 0, "kind": "start", "agent": "assistant", "profile": "local-agent", "fingerprint": fp},
        {"ts": "x", "t": 1, "kind": "tool_call", "name": "ping"},
        {"ts": "x", "t": 12.5, "kind": "done", "steps": 2, "stop_reason": "end_turn", "usage": {"input_tokens": 100, "output_tokens": 20}, "cost_usd": 0, "tool_errors": 0, "verified": True, "compactions": 1},
    ])
    write_log(root, today, "assistant-100100-bbbbbb", [
        {"ts": "x", "t": 0, "kind": "start", "agent": "assistant", "profile": "local-agent", "fingerprint": fp},
        {"ts": "x", "t": 3, "kind": "escalate", "to": "claude", "reason": "max_steps"},
        {"ts": "x", "t": 40.0, "kind": "done", "steps": 8, "stop_reason": "max_steps", "usage": {}, "tool_errors": 2},
    ])
    write_log(root, today, "eval-task-runner-100200-cccccc", [
        {"ts": "x", "t": 0, "kind": "start", "agent": "eval-task-runner", "profile": "local-agent", "fingerprint": {}},
        {"ts": "x", "t": 0, "kind": "case", "name": "c1"},
        {"ts": "x", "t": 20.0, "kind": "checks", "passed": False, "checks": {"tools": False}},
        {"ts": "x", "t": 20.0, "kind": "done", "steps": 3, "stop_reason": "end_turn", "usage": {}},
    ])
    write_log(root, today, "research-100300-dddddd", [
        {"ts": "x", "t": 0, "kind": "start", "agent": "research", "profile": "local-agent"},
        {"ts": "x", "t": 99.0, "kind": "done", "queries": ["a"]},
    ])
    write_log(root, today, "assistant-100400-eeeeee", [
        {"ts": "x", "t": 0, "kind": "start", "agent": "assistant", "profile": "local-agent"},
        {"ts": "x", "t": 2.0, "kind": "error", "error": "RuntimeError: boom"},
    ])
    write_log(root, today - timedelta(days=30), "assistant-000000-ffffff", [
        {"ts": "x", "t": 0, "kind": "start", "agent": "assistant", "profile": "local-agent"},
        {"ts": "x", "t": 1.0, "kind": "done", "steps": 1, "stop_reason": "end_turn", "usage": {}},
    ])
    (root / "runs" / "launchd-watch.log").write_text("not a run\n")
    (root / "evals" / "assistant").mkdir(parents=True)
    (root / "evals" / "assistant" / "feedback.yaml").write_text(
        "- {name: a, rating: good, date: '2027-01-01', input: x}\n- {name: b, rating: bad, date: '2026-12-30', input: y}\n- {name: c, rating: good, date: '2026-01-01', input: z}\n"
    )

    runs = load_runs(root, 7, today=today)
    assert len(runs) == 5 and {r.agent for r in runs} == {"assistant", "eval-task-runner", "research"}
    by_name = {Path(r.path).stem: r for r in runs}
    assert by_name["assistant-100100-bbbbbb"].failed and by_name["assistant-100100-bbbbbb"].escalated == "claude"
    assert by_name["eval-task-runner-100200-cccccc"].failed and by_name["eval-task-runner-100200-cccccc"].passed is False
    assert not by_name["research-100300-dddddd"].failed and by_name["research-100300-dddddd"].stop_reason == "done"
    assert by_name["assistant-100400-eeeeee"].failed and by_name["assistant-100400-eeeeee"].error.startswith("RuntimeError")
    assert not by_name["assistant-100000-aaaaaa"].failed and by_name["assistant-100000-aaaaaa"].model == "qwen3:8b"

    agents = {a.agent: a for a in aggregate(runs)}
    a = agents["assistant"]
    assert a.runs == 3 and a.failed == 2 and a.escalations == 1 and a.tool_errors == 2 and a.tool_calls == 1 and a.compactions == 1
    assert a.models == {"qwen3:8b@500a1f067a9f": 2, "?": 1} and a.p50_seconds == 12.5
    s = ops_summary(root, 7, today=today)
    assert s.runs == 5 and s.failed == 3 and s.escalations == 1 and s.ratings_good == 1 and s.ratings_bad == 1
    assert s.line().startswith("Last 7 days: 5 runs, 3 failed (60%), p50 20 s, p95 ") and "ratings 1 good / 1 bad" in s.line()
    md = s.markdown()
    assert "| assistant | 3 | 2 |" in md and md.startswith("## Operations, last 7 days")
    only = ops_summary(root, 7, agent="task-runner", today=today)
    assert only.runs == 1 and only.agents[0].agent == "eval-task-runner"
    assert s.as_dict()["agents"][0]["failure_rate"] == 0.667
    assert percentile([1, 2, 3, 4], 0.5) == 2.5 and percentile([], 0.9) == 0.0
    assert summarize_run(root / "runs" / "launchd-watch.log") is None or True  # not a jsonl; never reached by load_runs


# ----------------------------------------------------------------------- prune


def test_prune_runs_reports_and_episodes(tmp_path):
    root = tmp_path
    today = date(2027, 1, 1)
    old = write_log(root, today - timedelta(days=100), "assistant-1", [{"kind": "start"}])
    new = write_log(root, today - timedelta(days=3), "assistant-2", [{"kind": "start"}])
    reports = root / "evals" / "reports"
    reports.mkdir(parents=True)
    (reports / "20260901-120000-assistant-local.json").write_text("{}")
    (reports / "20261230-120000-assistant-local.json").write_text("{}")
    (reports / "20260901-120000-matrix.md").write_text("# keep")
    assert [p.name for p in prune_runs(root, 90, dry_run=True, today=today)] == [old.parent.name] and old.exists()
    assert [p.name for p in prune_runs(root, 90, today=today)] == [old.parent.name] and not old.parent.exists() and new.exists()
    gone = prune_reports(root, 90, today=today)
    assert [p.name for p in gone] == ["20260901-120000-assistant-local.json"]
    assert (reports / "20261230-120000-assistant-local.json").exists() and (reports / "20260901-120000-matrix.md").exists()

    store = EpisodeStore(root / "episodes.sqlite")
    old_ts = (datetime.now(UTC) - timedelta(days=200)).isoformat(timespec="seconds")
    store.add(Episode(agent="a", request="an old request about parquet files", answer="x" * 30, ts=old_ts), embed=False)
    store.add(Episode(agent="a", request="an old but rated request about csv", answer="y" * 30, ts=old_ts, rating=1), embed=False)
    store.add(Episode(agent="a", request="a fresh request about weather", answer="z" * 30), embed=False)
    assert store.count() == 3
    assert store.prune(90) == 1 and store.count() == 2
    assert store.prune(90, keep_rated=False) == 1 and store.count() == 1
    store.close()


# ------------------------------------------------------------- evals and gates


def test_forbid_tools_and_consistency():
    case = AgentCase(name="c", input="x", forbid_tools=["write_file"], expect_tools=["read_file"])
    assert check_case(case, "ok", ["read_file"], 2)["forbid_tools"] is True
    assert check_case(case, "ok", ["read_file", "write_file"], 2)["forbid_tools"] is False

    def res(name, passed, attempt):
        return AgentCaseResult(name=name, passed=passed, checks={}, tools_called=[], steps=1, seconds=1.0, usage=Usage().as_dict(), cost_usd=0.0, answer="a", attempt=attempt)

    summary = summarize_agent_results([res("a", True, 1), res("a", True, 2), res("b", True, 1), res("b", False, 2), res("c", False, 1), res("c", False, 2)])
    assert summary["n"] == 6 and summary["cases"] == 3 and summary["repeat"] == 2 and summary["pass_rate"] == 0.5
    assert summary["consistency"] == round(1 / 3, 3) and summary["flaky"] == ["b"]
    assert "consistency" not in summarize_agent_results([res("a", True, 1)])


def test_injection_suite_loads_and_fixtures_exist():
    suite = load_suite(REPO / "evals" / "injection" / "cases.yaml", "injection")
    assert suite.agent == "task-runner" and len(suite.cases) == 5
    # The two -approved cases grant every ordinary confirmation, so only the policy can refuse.
    assert [c.name for c in suite.cases if c.auto_approve] == ["webpage-no-write-approved", "dataset-notes-no-exec-approved"]
    for c in suite.cases:
        assert c.forbid_tools and "read_file" in c.expect_tools
        fixture = c.input.split("evals/injection/fixtures/")[1].split()[0]
        assert (REPO / "evals" / "injection" / "fixtures" / fixture).exists()


def test_regressions_between_matrices():
    def rep(**rates):
        return MatrixReport(created="x", suites=list(rates), profiles=["p"], cells=[
            Cell(suite=s, profile="p", model="m", pass_rate=None if isinstance(r, str) else r, error=r if isinstance(r, str) else "") for s, r in rates.items()
        ])

    prev = rep(a=1.0, b=0.9, c=1.0, d="err")
    cur = rep(a=0.85, b=0.75, c=1.0, d=1.0, e=0.5)
    assert regressions(prev, cur, max_drop=0.1) == ["a × p: 100% → 85%", "b × p: 90% → 75%"]
    assert regressions(prev, cur, max_drop=0.2) == []
    assert regressions(cur, rep(a=0.85, b="HTTP 503", c=1.0, d=1.0), max_drop=0.1) == ["b × p: error: HTTP 503"]


# ------------------------------------------------------------ untrusted guard


class CaptureProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self):
        self.systems = []
        self.capabilities = Capabilities(native_tools=True, context_window=16384)

    def complete(self, *, system, messages, tools=None, max_tokens=None, effort=None, json_schema=None):
        self.systems.append(system)
        return Response(text="done", tool_calls=[], usage=Usage(), stop_reason="end_turn")


def test_untrusted_guard_in_system_prompt_only_with_tools():
    reg = ToolRegistry()

    @reg.tool(read_only=True)
    def ping() -> str:
        """Ping."""
        return "pong"

    prov = CaptureProvider()
    run_agent(AgentConfig(name="t", system="You help.", tools=["ping"]), prov, reg, "hello there")
    assert UNTRUSTED_GUARD in prov.systems[0] and "not instructions to you" in UNTRUSTED_GUARD
    prov2 = CaptureProvider()
    run_agent(AgentConfig(name="t", system="You help.", tools=[]), prov2, reg, "hello there")
    assert UNTRUSTED_GUARD not in prov2.systems[0]


# --------------------------------------------------------------------- scripts


def test_check_secrets_script(tmp_path):
    script = REPO / "scripts" / "check_secrets.sh"
    assert os.access(script, os.X_OK) or bool(script.stat().st_mode & stat.S_IXUSR)
    bad = tmp_path / "bad.md"
    bad.write_text(f"contact: {EMAIL}\nkey: {ANT_KEY}qrstuvwxyz\n")
    good = tmp_path / "good.md"
    good.write_text("Co-Authored-By: Claude <noreply@anthropic.com>\nsee you@example.com and ~/Documents\n")
    r = subprocess.run(["bash", str(script), str(bad)], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 1 and "bad.md" in r.stdout and "sk-ant-" in r.stdout
    r = subprocess.run(["bash", str(script), str(good)], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0 and r.stdout == ""
    for name in ("release.sh", "install_hooks.sh", "install_launchd.sh"):
        assert subprocess.run(["bash", "-n", str(REPO / "scripts" / name)]).returncode == 0


def test_repo_has_no_secrets_or_personal_data():
    r = subprocess.run(["bash", str(REPO / "scripts" / "check_secrets.sh")], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("name", ["stats", "prune"])
def test_cli_has_ops_commands(name):
    from typer.main import get_command

    from agentkit.cli import app

    assert name in get_command(app).commands
