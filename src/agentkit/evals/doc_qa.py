"""doc-qa eval: retrieval hit rate, keyword coverage and citation validity per model profile.

Cases live in evals/doc-qa/questions.yaml:

    k: 6
    questions:
      - q: "What problem does the paper address?"
        expect_doc: "arxiv-2501"          # substring of title or filename (optional)
        expect_pages: [1, 2]              # any of these pages must be in a hit (optional)
        keywords: ["trajectory", "delay"] # answer must mention at least min_keywords
        min_keywords: 1

A case without expect_doc and expect_pages is treated as unanswerable from the corpus:
retrieval is not scored and the citation check passes as long as no invalid citation appears.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from ..llm.base import Provider
from ..rag.answer import answer_with_passages
from ..rag.service import RagService


@dataclass
class Case:
    q: str
    expect_doc: str | None = None
    expect_pages: list[int] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    min_keywords: int = 1


@dataclass
class CaseResult:
    q: str
    retrieval_hit: bool | None
    top: list[str]
    keyword_hits: list[str]
    keyword_pass: bool | None
    citations_pass: bool | None
    n_cited: int
    n_dropped: int
    answer: str
    seconds: float


def load_cases(path: Path) -> tuple[int, list[Case]]:
    raw = yaml.safe_load(path.read_text()) or {}
    cases = [Case(**c) for c in raw.get("questions") or []]
    return int(raw.get("k", 6)), cases


def _doc_matches(chunk: dict[str, Any], needle: str) -> bool:
    n = needle.lower()
    return n in str(chunk["doc_title"]).lower() or n in Path(str(chunk["source"])).name.lower()


def run_case(case: Case, svc: RagService, provider: Provider | None, k: int) -> CaseResult:
    started = time.monotonic()
    hits = svc.retriever.search(case.q, k=k)
    top = [f"{Path(h.chunk['source']).name} p.{h.chunk['page_start']}" for h in hits]

    retrieval_hit: bool | None = None
    if case.expect_doc or case.expect_pages:
        retrieval_hit = False
        for h in hits:
            c = h.chunk
            doc_ok = not case.expect_doc or _doc_matches(c, case.expect_doc)
            page_ok = not case.expect_pages or any(int(c["page_start"]) <= p <= int(c["page_end"]) for p in case.expect_pages)
            if doc_ok and page_ok:
                retrieval_hit = True
                break

    answer_text = ""
    keyword_hits: list[str] = []
    keyword_pass: bool | None = None
    citations_pass: bool | None = None
    n_cited = n_dropped = 0
    if provider is not None:
        ans = answer_with_passages(case.q, hits, provider)
        answer_text = ans.text
        low = answer_text.lower()
        keyword_hits = [kw for kw in case.keywords if kw.lower() in low]
        if case.keywords:
            keyword_pass = len(keyword_hits) >= case.min_keywords
        n_cited, n_dropped = len(ans.cited), len(ans.dropped_citations)
        answerable = bool(case.expect_doc or case.expect_pages)
        # An unanswerable case (no expected doc or pages) passes when the model cites
        # nothing invalid; a grounded case must cite at least one valid passage.
        citations_pass = n_dropped == 0 and (n_cited >= 1 or not answerable)

    return CaseResult(
        q=case.q,
        retrieval_hit=retrieval_hit,
        top=top,
        keyword_hits=keyword_hits,
        keyword_pass=keyword_pass,
        citations_pass=citations_pass,
        n_cited=n_cited,
        n_dropped=n_dropped,
        answer=answer_text,
        seconds=round(time.monotonic() - started, 2),
    )


def run_eval(
    cases: list[Case],
    svc: RagService,
    provider: Provider | None,
    k: int,
    on_case: Callable[[CaseResult], None] | None = None,
) -> list[CaseResult]:
    results: list[CaseResult] = []
    for case in cases:
        res = run_case(case, svc, provider, k)
        results.append(res)
        if on_case:
            on_case(res)
    return results


def _rate(values: list[bool | None]) -> float | None:
    scored = [v for v in values if v is not None]
    return round(sum(1 for v in scored if v) / len(scored), 3) if scored else None


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    return {
        "n": len(results),
        "retrieval_hit_rate": _rate([r.retrieval_hit for r in results]),
        "keyword_pass_rate": _rate([r.keyword_pass for r in results]),
        "citation_pass_rate": _rate([r.citations_pass for r in results]),
        "mean_seconds": round(sum(r.seconds for r in results) / len(results), 2) if results else 0.0,
    }


def save_report(root: Path, name: str, profile: str, results: list[CaseResult], summary: dict[str, Any]) -> Path:
    out_dir = root / "evals" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{stamp}-{name}-{profile}.json"
    path.write_text(
        json.dumps(
            {"name": name, "profile": profile, "summary": summary, "results": [asdict(r) for r in results]},
            indent=2,
            ensure_ascii=False,
        )
    )
    return path
