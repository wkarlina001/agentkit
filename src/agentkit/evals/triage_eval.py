"""Triage eval: does a model score known items the way the user would?

Cases live in evals/triage/cases.yaml:

    batch_size: 10
    items:
      - title: "..."
        summary: "..."
        source: arxiv
        expect: [7, 10]        # inclusive score range that counts as a pass

Scores come from agentkit.watch.triage with the same prompt the weekly digest uses, so the
pass rate says directly whether a model is good enough to run the watcher.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from ..llm.base import Provider, Usage
from ..watch.config import Topic
from ..watch.items import Item
from ..watch.triage import triage


@dataclass
class TriageCase:
    item: Item
    expect: tuple[int, int]


@dataclass
class TriageCaseResult:
    title: str
    expect: tuple[int, int]
    score: int | None
    topic: str
    why: str
    passed: bool


def load_triage_cases(path: Path) -> tuple[int, list[TriageCase]]:
    raw = yaml.safe_load(path.read_text()) or {}
    cases: list[TriageCase] = []
    for i, c in enumerate(raw.get("items") or []):
        lo, hi = c.get("expect") or [0, 10]
        item = Item(
            title=str(c["title"]),
            url=str(c.get("url") or f"https://example.test/{i}"),
            source=str(c.get("source") or "rss"),
            source_name=str(c.get("source_name") or ""),
            summary=str(c.get("summary") or ""),
            published=str(c.get("published") or ""),
        )
        cases.append(TriageCase(item=item, expect=(int(lo), int(hi))))
    return int(raw.get("batch_size", 10)), cases


def run_triage_eval(
    cases: list[TriageCase],
    topics: list[Topic],
    profile_text: str,
    provider: Provider,
    *,
    batch_size: int = 10,
    effort: str | None = "none",
) -> tuple[list[TriageCaseResult], Usage, float]:
    started = time.monotonic()
    scored, usage = triage([c.item for c in cases], topics, profile_text, provider, batch_size=batch_size, effort=effort)
    by_title = {t.item.title: t for t in scored}
    results: list[TriageCaseResult] = []
    for c in cases:
        t = by_title.get(c.item.title)
        score = t.score if t else None
        lo, hi = c.expect
        results.append(
            TriageCaseResult(
                title=c.item.title,
                expect=c.expect,
                score=score,
                topic=t.topic if t else "",
                why=t.why if t else "",
                passed=score is not None and lo <= score <= hi,
            )
        )
    return results, usage, round(time.monotonic() - started, 1)


def summarize_triage(results: list[TriageCaseResult], usage: Usage, seconds: float) -> dict[str, Any]:
    n = len(results)
    scored = [r for r in results if r.score is not None]
    errors = [max(0, r.expect[0] - r.score, r.score - r.expect[1]) for r in scored]
    return {
        "n": n,
        "pass_rate": round(sum(1 for r in results if r.passed) / n, 3) if n else None,
        "unscored": n - len(scored),
        "mean_out_of_range": round(sum(errors) / len(errors), 2) if errors else None,
        "mean_seconds": round(seconds / n, 1) if n else 0.0,
        "seconds": seconds,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
    }


def save_triage_report(root: Path, label: str, results: list[TriageCaseResult], summary: dict[str, Any]) -> Path:
    out_dir = root / "evals" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{stamp}-triage-{label}.json"
    path.write_text(json.dumps({"suite": "triage", "profile": label, "summary": summary, "results": [asdict(r) for r in results]}, indent=2, ensure_ascii=False))
    return path
