"""Ratings on agent answers (/good and /bad in chat, `agentkit runs rate`).

A rating does two things: it marks the run's episode so recall prefers or excludes it, and it
writes the turn to evals/<agent>/feedback.yaml, where a good turn becomes an eval case (same
input, the tools that were used must be used again) and a bad one is kept with your note as a
case to write by hand.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import yaml

from .harness.context import open_episodes
from .harness.episodes import Episode, _trim, tool_summary

NETWORK_TOOLS = {"search_web", "fetch_url", "search_arxiv", "search_hn", "search_github", "search_openalex", "search_semantic_scholar", "read_rss"}


def feedback_file(root: Path, agent: str) -> Path:
    return root / "evals" / agent / "feedback.yaml"


def load_feedback_entries(root: Path, agent: str) -> list[dict[str, Any]]:
    path = feedback_file(root, agent)
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text()) or []
    return [e for e in raw if isinstance(e, dict) and e.get("input")]


def rate_run(root: Path, agent: str, user_input: str, result: Any, verdict: str, *, note: str = "", run_path: str = "", profile: str = "") -> str:
    if verdict not in ("good", "bad"):
        raise ValueError("verdict must be good or bad")
    rating = 1 if verdict == "good" else -1
    store = open_episodes(root, embed=False)
    try:
        ep = store.by_run(run_path) if run_path else None
        if ep is None:
            ep = Episode(
                agent=agent, profile=profile, request=_trim(user_input, 1200), answer=_trim(result.text, 1500),
                tools=tool_summary(result.tool_calls), steps=result.steps, stop_reason=result.stop_reason,
                tool_errors=int(getattr(result, "tool_errors", 0)), run_path=run_path,
            )
        ep.rating, ep.note = rating, note or ep.note
        store.add(ep)
    finally:
        store.close()

    path = feedback_file(root, agent)
    entries = load_feedback_entries(root, agent)
    entries = [e for e in entries if not (run_path and e.get("run") == run_path)]
    tools = ep.tool_names()
    entries.append({
        "name": f"fb-{time.strftime('%Y%m%d')}-{ep.id[:6]}",
        "rating": verdict,
        "date": time.strftime("%Y-%m-%d"),
        "input": user_input,
        "tools": tools,
        "network": any(t.startswith("github_") or t in NETWORK_TOOLS for t in tools),
        "answer": _trim(result.text, 300),
        "note": note,
        "run": run_path,
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Rated chat turns (/good, /bad, agentkit runs rate). Good turns run as eval cases in\n"
        "# `agentkit evals run <agent>`: same input, the same tools must be used. Bad turns are kept\n"
        "# with your note so you can turn them into a case in cases.yaml.\n"
    )
    path.write_text(header + yaml.safe_dump(entries, sort_keys=False, allow_unicode=True, width=100))
    effect = "preferred in recall" if rating > 0 else "excluded from recall"
    rel = path.relative_to(root) if path.is_relative_to(root) else path
    return f"rated {verdict}: episode {ep.id[:8]} {effect}; saved to {rel}"


def feedback_cases(root: Path, agent: str) -> list[dict[str, Any]]:
    """Good rated turns as raw case dicts for evals.agents.load_suite."""
    out = []
    for e in load_feedback_entries(root, agent):
        if e.get("rating") != "good":
            continue
        out.append({
            "name": e.get("name") or f"fb-{len(out)}",
            "input": e["input"],
            "expect_tools": list(e.get("tools") or []),
            "auto_approve": True,
            "network": bool(e.get("network")),
            "origin": "feedback",
        })
    return out
