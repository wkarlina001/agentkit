"""Operational statistics from the run logs: what the agents did over the last N days.

Reads runs/YYYY-MM-DD/*.jsonl (chat, serve, eval, research and watch runs alike) and the
feedback files, and answers the questions an operator asks: how many runs, how many failed,
how long they take at the median and the tail, how often tools error, how often a run was
escalated or compacted, what was rated, which model builds were in play.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from ..harness.runlog import read_run

FAIL_STOPS = {"max_steps", "timeout"}


@dataclass
class RunSummary:
    path: str
    agent: str
    profile: str
    ts: str
    seconds: float | None
    steps: int
    stop_reason: str
    tool_calls: int
    tool_errors: int
    compactions: int
    tool_compressions: int
    verified: bool | None
    escalated: str
    error: str
    passed: bool | None  # eval runs only
    failed: bool
    cost_usd: float
    input_tokens: int
    output_tokens: int
    model: str
    digest: str
    blocked: int = 0  # tool calls refused by a gate or the untrusted-content policy
    suspects: int = 0  # tool results that addressed the model directly


def summarize_run(path: Path) -> RunSummary | None:
    try:
        recs = read_run(path)
    except (OSError, json.JSONDecodeError):
        return None
    if not recs:
        return None

    def first(kind: str) -> dict[str, Any] | None:
        return next((r for r in recs if r.get("kind") == kind), None)

    start = first("start") or {}
    done, err, checks, esc = first("done"), first("error"), first("checks"), first("escalate")
    fp = start.get("fingerprint") or {}
    if done is not None:
        stop = str(done.get("stop_reason") or "done")
    else:
        stop = "error" if err else "incomplete"
    usage = (done or {}).get("usage") or {}
    verified = (done or {}).get("verified")
    passed = checks.get("passed") if checks else None
    failed = bool(err) or stop in FAIL_STOPS or stop == "incomplete" or verified is False or passed is False
    last = done or err or recs[-1]
    return RunSummary(
        path=str(path),
        agent=str(start.get("agent") or path.stem.rsplit("-", 2)[0]),
        profile=str(start.get("profile") or ""),
        ts=str(start.get("ts") or recs[0].get("ts") or ""),
        seconds=float(last["t"]) if isinstance(last.get("t"), (int, float)) else None,
        steps=int((done or {}).get("steps") or 0),
        stop_reason=stop,
        tool_calls=sum(1 for r in recs if r.get("kind") == "tool_call"),
        tool_errors=int((done or {}).get("tool_errors") or 0),
        compactions=int((done or {}).get("compactions") or 0),
        tool_compressions=int((done or {}).get("tool_compressions") or 0),
        verified=verified if isinstance(verified, bool) else None,
        escalated=str(esc.get("to") or "") if esc else "",
        error=str(err.get("error") or "")[:200] if err else "",
        passed=passed if isinstance(passed, bool) else None,
        failed=failed,
        cost_usd=float((done or {}).get("cost_usd") or 0.0),
        input_tokens=int(usage.get("input_tokens") or 0),
        output_tokens=int(usage.get("output_tokens") or 0),
        model=str(fp.get("model") or ""),
        digest=str(fp.get("digest") or ""),
        blocked=int((done or {}).get("blocked") or 0),
        suspects=int((done or {}).get("suspects") or 0),
    )


def load_runs(root: Path, days: int, *, agent: str | None = None, today: date | None = None) -> list[RunSummary]:
    runs_dir = root / "runs"
    if not runs_dir.exists():
        return []
    since = (today or date.today()) - timedelta(days=days)
    out: list[RunSummary] = []
    for folder in sorted(runs_dir.iterdir()):
        try:
            day = date.fromisoformat(folder.name)
        except ValueError:
            continue
        if not folder.is_dir() or day < since:
            continue
        for path in sorted(folder.glob("*.jsonl")):
            s = summarize_run(path)
            if s is None or (agent and agent not in (s.agent, s.agent.split("-", 1)[-1])):
                continue
            out.append(s)
    return out


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 1)


@dataclass
class AgentStats:
    agent: str
    runs: int = 0
    failed: int = 0
    p50_seconds: float = 0.0
    p95_seconds: float = 0.0
    mean_steps: float = 0.0
    tool_calls: int = 0
    tool_errors: int = 0
    escalations: int = 0
    compactions: int = 0
    tool_compressions: int = 0
    verify_failures: int = 0
    blocked: int = 0
    suspects: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    models: dict[str, int] = field(default_factory=dict)

    @property
    def failure_rate(self) -> float:
        return round(self.failed / self.runs, 3) if self.runs else 0.0

    @property
    def tool_error_rate(self) -> float:
        return round(self.tool_errors / self.tool_calls, 3) if self.tool_calls else 0.0


def aggregate(runs: list[RunSummary]) -> list[AgentStats]:
    by: dict[str, list[RunSummary]] = {}
    for r in runs:
        by.setdefault(r.agent, []).append(r)
    out: list[AgentStats] = []
    for agent, rs in sorted(by.items()):
        secs = [r.seconds for r in rs if r.seconds is not None]
        st = AgentStats(agent=agent, runs=len(rs))
        st.failed = sum(1 for r in rs if r.failed)
        st.p50_seconds, st.p95_seconds = percentile(secs, 0.5), percentile(secs, 0.95)
        st.mean_steps = round(sum(r.steps for r in rs) / len(rs), 1)
        st.tool_calls = sum(r.tool_calls for r in rs)
        st.tool_errors = sum(r.tool_errors for r in rs)
        st.escalations = sum(1 for r in rs if r.escalated)
        st.compactions = sum(r.compactions for r in rs)
        st.tool_compressions = sum(r.tool_compressions for r in rs)
        st.verify_failures = sum(1 for r in rs if r.verified is False)
        st.blocked = sum(r.blocked for r in rs)
        st.suspects = sum(r.suspects for r in rs)
        st.cost_usd = round(sum(r.cost_usd for r in rs), 4)
        st.input_tokens = sum(r.input_tokens for r in rs)
        st.output_tokens = sum(r.output_tokens for r in rs)
        for r in rs:
            key = (r.model + (f"@{r.digest}" if r.digest else "")) if r.model else "?"
            st.models[key] = st.models.get(key, 0) + 1
        out.append(st)
    return out


def ratings_in_window(root: Path, since: date) -> tuple[int, int]:
    """(good, bad) ratings recorded in evals/*/feedback.yaml on or after `since`."""
    good = bad = 0
    for fb in (root / "evals").glob("*/feedback.yaml") if (root / "evals").exists() else []:
        try:
            entries = yaml.safe_load(fb.read_text()) or []
        except (OSError, yaml.YAMLError):
            continue
        for e in entries:
            if not isinstance(e, dict):
                continue
            try:
                day = date.fromisoformat(str(e.get("date") or "")[:10])
            except ValueError:
                continue
            if day < since:
                continue
            if e.get("rating") == "good":
                good += 1
            elif e.get("rating") == "bad":
                bad += 1
    return good, bad


@dataclass
class OpsSummary:
    days: int
    since: str
    runs: int
    failed: int
    p50_seconds: float
    p95_seconds: float
    escalations: int
    tool_calls: int
    tool_errors: int
    compactions: int
    ratings_good: int
    ratings_bad: int
    cost_usd: float
    blocked: int = 0
    suspects: int = 0
    agents: list[AgentStats] = field(default_factory=list)

    @property
    def failure_rate(self) -> float:
        return round(self.failed / self.runs, 3) if self.runs else 0.0

    def line(self) -> str:
        if not self.runs:
            return f"Last {self.days} days: no runs."
        return (
            f"Last {self.days} days: {self.runs} runs, {self.failed} failed ({self.failure_rate * 100:.0f}%), "
            f"p50 {self.p50_seconds:.0f} s, p95 {self.p95_seconds:.0f} s, {self.escalations} escalations, "
            f"{self.tool_errors} tool errors in {self.tool_calls} calls, ratings {self.ratings_good} good / {self.ratings_bad} bad"
            + (f", {self.blocked} blocked calls" if self.blocked else "")
            + (f", {self.suspects} suspect results" if self.suspects else "")
            + (f", cost ${self.cost_usd:.2f}" if self.cost_usd else "")
        )

    def markdown(self) -> str:
        lines = [f"## Operations, last {self.days} days", "", self.line(), ""]
        if self.agents:
            lines += [
                "| agent | runs | failed | p50 s | p95 s | steps | tool errors | blocked | suspect | escalations | compactions | models |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|",
            ]
            for a in self.agents:
                models = ", ".join(f"{m} ×{n}" if len(a.models) > 1 else m for m, n in sorted(a.models.items()))
                lines.append(
                    f"| {a.agent} | {a.runs} | {a.failed} | {a.p50_seconds:.0f} | {a.p95_seconds:.0f} | {a.mean_steps} | "
                    f"{a.tool_errors}/{a.tool_calls} | {a.blocked} | {a.suspects} | {a.escalations} | {a.compactions} | {models} |"
                )
        lines.append("")
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["failure_rate"] = self.failure_rate
        for a, src in zip(d["agents"], self.agents):
            a["failure_rate"], a["tool_error_rate"] = src.failure_rate, src.tool_error_rate
        return d


def ops_summary(root: Path, days: int = 7, *, agent: str | None = None, today: date | None = None) -> OpsSummary:
    today = today or date.today()
    since = today - timedelta(days=days)
    runs = load_runs(root, days, agent=agent, today=today)
    secs = [r.seconds for r in runs if r.seconds is not None]
    good, bad = ratings_in_window(root, since)
    return OpsSummary(
        days=days,
        since=since.isoformat(),
        runs=len(runs),
        failed=sum(1 for r in runs if r.failed),
        p50_seconds=percentile(secs, 0.5),
        p95_seconds=percentile(secs, 0.95),
        escalations=sum(1 for r in runs if r.escalated),
        tool_calls=sum(r.tool_calls for r in runs),
        tool_errors=sum(r.tool_errors for r in runs),
        compactions=sum(r.compactions for r in runs),
        ratings_good=good,
        ratings_bad=bad,
        cost_usd=round(sum(r.cost_usd for r in runs), 4),
        blocked=sum(r.blocked for r in runs),
        suspects=sum(r.suspects for r in runs),
        agents=aggregate(runs),
    )


def now_utc() -> datetime:
    return datetime.now(UTC)
