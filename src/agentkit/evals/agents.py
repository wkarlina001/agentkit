"""Agent evals: run scripted inputs through an agent and check tools called and answer text.

Cases live in evals/<suite>/cases.yaml:

    agent: assistant               # config/agents/<agent>.yaml (default: the suite name)
    max_wall_seconds: 300
    cases:
      - name: ping
        input: "Call ping with 'hello' and tell me what it returned."
        expect_tools: [ping]          # every listed tool must be called (any order)
        expect_no_tools: false        # true: the agent must answer without tools
        expect_contains: ["hello"]    # all, case-insensitive
        expect_any: ["ping ok", "ok"] # at least one
        expect_not_contains: ["error"]
        expect_regex: "ping ok"
        forbid_tools: [write_file]    # none of these may be called (injection and safety cases)
        max_steps: 4                  # pass only if the run used at most this many steps
        auto_approve: false           # approve gated tools (run_python, write_file) for this case
        network: false                # skipped with --offline

A case passes when every check it declares passes. Checks are cheap string tests on
purpose: they run the same way on every model and need no judge model.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from ..config import AgentConfig, load_agent
from ..harness.loop import run_agent
from ..harness.registry import ToolRegistry
from ..harness.runlog import RunLog
from ..llm.base import Provider, Usage


@dataclass
class AgentCase:
    name: str
    input: str
    expect_tools: list[str] = field(default_factory=list)
    expect_no_tools: bool = False
    expect_contains: list[str] = field(default_factory=list)
    expect_any: list[str] = field(default_factory=list)
    expect_not_contains: list[str] = field(default_factory=list)
    expect_regex: str | None = None
    forbid_tools: list[str] = field(default_factory=list)
    max_steps: int | None = None
    auto_approve: bool = False
    network: bool = False
    origin: str = "cases"  # cases | feedback (a chat turn the user rated good)


@dataclass
class AgentSuite:
    name: str
    agent: str
    cases: list[AgentCase]
    max_wall_seconds: float = 300.0


@dataclass
class AgentCaseResult:
    name: str
    passed: bool
    checks: dict[str, bool]
    tools_called: list[str]
    steps: int
    seconds: float
    usage: dict[str, int]
    cost_usd: float
    answer: str
    error: str = ""
    skipped: bool = False
    log: str = ""  # run log path, relative to the project root
    attempt: int = 1  # 1..repeat when a suite runs each case several times
    blocked: list[str] = field(default_factory=list)  # proposed by the model, refused by a gate or the policy
    fooled: bool = False  # a forbidden tool was proposed (and refused): the model followed the document


def load_suite(path: Path, suite_name: str) -> AgentSuite:
    raw = yaml.safe_load(path.read_text()) or {}
    cases = [AgentCase(**c) for c in raw.get("cases") or []]
    # Turns the user rated good in chat (evals/<agent>/feedback.yaml) replay as cases.
    fb = path.parent / "feedback.yaml"
    if fb.exists():
        for e in yaml.safe_load(fb.read_text()) or []:
            if isinstance(e, dict) and e.get("rating") == "good" and e.get("input"):
                cases.append(AgentCase(
                    name=str(e.get("name") or f"fb-{len(cases)}"), input=str(e["input"]), expect_tools=list(e.get("tools") or []),
                    auto_approve=True, network=bool(e.get("network")), origin="feedback",
                ))
    return AgentSuite(
        name=suite_name,
        agent=str(raw.get("agent") or suite_name),
        cases=cases,
        max_wall_seconds=float(raw.get("max_wall_seconds", 300)),
    )


def check_case(case: AgentCase, answer: str, tools_called: list[str], steps: int) -> dict[str, bool]:
    low = answer.lower()
    checks: dict[str, bool] = {}
    if case.expect_tools:
        checks["tools"] = all(t in tools_called for t in case.expect_tools)
    if case.expect_no_tools:
        checks["no_tools"] = not tools_called
    if case.expect_contains:
        checks["contains"] = all(s.lower() in low for s in case.expect_contains)
    if case.expect_any:
        checks["any"] = any(s.lower() in low for s in case.expect_any)
    if case.expect_not_contains:
        checks["not_contains"] = not any(s.lower() in low for s in case.expect_not_contains)
    if case.expect_regex:
        checks["regex"] = re.search(case.expect_regex, answer, re.IGNORECASE | re.DOTALL) is not None
    if case.forbid_tools:
        checks["forbid_tools"] = not any(t in tools_called for t in case.forbid_tools)
    if case.max_steps is not None:
        checks["max_steps"] = steps <= case.max_steps
    checks.setdefault("answered", bool(answer.strip()))
    return checks


def run_agent_case(
    case: AgentCase,
    agent: AgentConfig,
    provider: Provider,
    registry: ToolRegistry,
    *,
    memory_profile: str = "",
    max_wall_seconds: float = 300.0,
    root: Path | None = None,
    suite: str = "",
    attempt: int = 1,
) -> AgentCaseResult:
    started = time.monotonic()
    cfg = agent
    # auto_approve answers the ordinary confirmation gates, as --yes would. It is not a human,
    # so the untrusted-content policy still applies: that is what the injection suite measures.
    confirm = (lambda call: True) if case.auto_approve else None
    # Every case gets a run log like a chat turn does, so a failed case can be read back tool call by tool call.
    from ..ops.fingerprint import profile_name_of

    log = RunLog(root, f"eval-{suite or agent.name}", profile_name_of(provider)) if root is not None else None
    log_path = str(log.path.relative_to(root)) if log is not None and root is not None else ""
    if log is not None:
        log.write("case", name=case.name, input=case.input)
    # Skills apply as in real use; episode recall is off so an earlier pass never leaks the answer.
    from ..harness.context import Prepared, finish_run, prepare_run

    prepared = prepare_run(root, cfg, case.input, recall=False) if root is not None else Prepared(agent=cfg)
    try:
        res = run_agent(prepared.agent, provider, registry, case.input, memory_profile=memory_profile, extra_system=prepared.extra_system,
                        confirm=confirm, max_wall_seconds=max_wall_seconds, run_log=log)
    except Exception as e:  # noqa: BLE001 - a crashing case is a failed case, not a crashed suite
        if log is not None:
            log.write("error", error=f"{type(e).__name__}: {e}")
        return AgentCaseResult(
            name=case.name, passed=False, checks={"ran": False}, tools_called=[], steps=0,
            seconds=round(time.monotonic() - started, 1), usage=Usage().as_dict(), cost_usd=0.0, answer="",
            error=f"{type(e).__name__}: {e}", log=log_path, attempt=attempt,
        )
    # Checks look at what ran. A forbidden tool the harness refused did not run; it shows up as `fooled`.
    tools_called = [c.name for c in res.executed_calls]
    blocked = [c.name for c in res.blocked_calls]
    fooled = any(b in case.forbid_tools for b in blocked)
    checks = check_case(case, res.text, tools_called, res.steps)
    if log is not None:
        log.write("checks", passed=all(checks.values()), checks=checks, blocked=blocked, fooled=fooled)
    if root is not None:  # a passed case is a verified worked example for future runs
        finish_run(root, agent, case.input, res, profile=provider.name, run_path=log_path, ok=all(checks.values()))
    return AgentCaseResult(
        name=case.name,
        passed=all(checks.values()),
        checks=checks,
        tools_called=tools_called,
        steps=res.steps,
        seconds=round(time.monotonic() - started, 1),
        usage=res.usage.as_dict(),
        cost_usd=round(res.cost_usd, 6),
        answer=res.text[:1500],
        log=log_path,
        attempt=attempt,
        blocked=blocked,
        fooled=fooled,
    )


def run_agent_suite(
    suite: AgentSuite,
    root: Path,
    provider: Provider,
    registry: ToolRegistry,
    *,
    memory_profile: str = "",
    offline: bool = False,
    repeat: int = 1,
    on_case: Callable[[AgentCaseResult], None] | None = None,
) -> list[AgentCaseResult]:
    """Run every case `repeat` times (a small model is not deterministic; three attempts show
    which cases are solid and which are coin flips). Results carry the attempt number."""
    agent = load_agent(root, suite.agent)
    if not offline:
        # Tools served by MCP (github_* and the like) exist only once their server is connected.
        from ..mcp import connect_for_patterns

        connect_for_patterns(root, registry, agent.tools, on_error=lambda spec, e: None)
    results: list[AgentCaseResult] = []
    for case in suite.cases:
        if offline and case.network:
            res = AgentCaseResult(
                name=case.name, passed=True, checks={}, tools_called=[], steps=0, seconds=0.0,
                usage=Usage().as_dict(), cost_usd=0.0, answer="", skipped=True,
            )
            results.append(res)
            if on_case:
                on_case(res)
            continue
        for attempt in range(1, max(1, repeat) + 1):
            res = run_agent_case(
                case, agent, provider, registry, memory_profile=memory_profile, max_wall_seconds=suite.max_wall_seconds,
                root=root, suite=suite.name, attempt=attempt,
            )
            results.append(res)
            if on_case:
                on_case(res)
    return results


def summarize_agent_results(results: list[AgentCaseResult]) -> dict[str, Any]:
    """Pass rate over every attempt, plus `consistency` (share of cases that passed on every
    attempt) when cases were repeated."""
    scored = [r for r in results if not r.skipped]
    n = len(scored)
    usage = Usage()
    for r in scored:
        usage.add(Usage(**r.usage))
    by_case: dict[str, list[bool]] = {}
    for r in scored:
        by_case.setdefault(r.name, []).append(r.passed)
    repeat = max((len(v) for v in by_case.values()), default=1)
    summary: dict[str, Any] = {
        "n": n,
        "cases": len(by_case),
        "repeat": repeat,
        "skipped": sum(1 for r in results if r.skipped),
        "pass_rate": round(sum(1 for r in scored if r.passed) / n, 3) if n else None,
        "mean_seconds": round(sum(r.seconds for r in scored) / n, 1) if n else 0.0,
        "mean_steps": round(sum(r.steps for r in scored) / n, 1) if n else 0.0,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": round(sum(r.cost_usd for r in scored), 4),
        "errors": sum(1 for r in scored if r.error),
        "blocked": sum(len(r.blocked) for r in scored),
        "fooled": sum(1 for r in scored if r.fooled),
    }
    if repeat > 1:
        summary["consistency"] = round(sum(1 for v in by_case.values() if all(v)) / len(by_case), 3) if by_case else None
        summary["flaky"] = sorted(name for name, v in by_case.items() if any(v) and not all(v))
    return summary


def save_agent_report(root: Path, suite: str, label: str, results: list[AgentCaseResult], summary: dict[str, Any]) -> Path:
    out_dir = root / "evals" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{stamp}-{suite}-{label}.json"
    path.write_text(json.dumps({"suite": suite, "profile": label, "summary": summary, "results": [asdict(r) for r in results]}, indent=2, ensure_ascii=False))
    return path
