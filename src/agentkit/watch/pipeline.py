"""The watcher run: collect → dedupe → drop seen → triage → synthesise → write → mark seen."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..llm.base import Provider, Usage
from .config import WatchConfig
from .digest import Theme, digest_path, render_digest, synthesize_themes
from .items import dedupe
from .seen import SeenStore
from .sources import SourceReport, collect, since_datetime
from .triage import Triaged, triage

Progress = Callable[[str, str], None]


@dataclass
class WatchResult:
    path: Path | None
    markdown: str
    collected: int
    deduped: int
    already_seen: int
    new: int
    kept: int
    themes: list[Theme]
    reports: list[SourceReport]
    usage: Usage
    seconds: float
    dry_run: bool = False
    errors: list[str] = field(default_factory=list)


def run_watch(
    root: Path,
    cfg: WatchConfig,
    store: SeenStore,
    *,
    provider: Provider | None,
    triage_provider: Provider | None,
    profile_text: str = "",
    days: int | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    no_triage: bool = False,
    no_synth: bool = False,
    out: Path | None = None,
    model_label: str = "",
    on_progress: Progress | None = None,
    log: Callable[..., None] | None = None,
    feedback: list[Any] | None = None,
) -> WatchResult:
    say = on_progress or (lambda stage, msg: None)
    note = log or (lambda kind, **payload: None)
    started = time.monotonic()
    usage = Usage()
    errors: list[str] = []
    now = datetime.now(UTC)
    since = since_datetime(days or cfg.lookback_days, now)
    today = now.date().isoformat()

    # 1. collect
    say("collect", f"{len(cfg.enabled_sources())} sources, since {since.date().isoformat()}")
    items, reports = collect(cfg.enabled_sources(), since, on_progress=lambda r: say("source", _report_line(r)))
    note("collect", items=len(items), reports=[{"source": r.spec.label(), "count": r.count, "error": r.error} for r in reports])

    # 2. dedupe within the run, then against earlier digests
    items, dropped = dedupe(items)
    new_items, already_seen = store.filter_new(items)
    new_items.sort(key=lambda it: it.published or "", reverse=True)
    if limit is not None:
        new_items = new_items[:limit]
    say("dedupe", f"{len(items)} unique ({dropped} duplicates), {already_seen} seen before, {len(new_items)} new")
    note("dedupe", unique=len(items), duplicates=dropped, seen=already_seen, new=len(new_items))

    stats = {
        "collected": len(items) + dropped,
        "sources_ok": sum(1 for r in reports if not r.error),
        "new": len(new_items),
        "untriaged": 0,
    }
    if not new_items:
        md = render_digest(
            date=today, since=since.date().isoformat(), kept=[], themes=[], reports=reports,
            stats=stats, model=model_label, min_score=cfg.min_score,
        )
        return WatchResult(
            path=None, markdown=md, collected=stats["collected"], deduped=dropped, already_seen=already_seen,
            new=0, kept=0, themes=[], reports=reports, usage=usage, seconds=time.monotonic() - started, dry_run=dry_run,
        )

    # 3. triage
    if no_triage or triage_provider is None:
        scored = [Triaged(item=it, score=None, topic=it.topic) for it in new_items]
    else:
        say("triage", f"{len(new_items)} items in batches of {cfg.batch_size}" + (f", {len(feedback)} past verdicts as examples" if feedback else ""))
        try:
            scored, t_usage = triage(
                new_items, cfg.topics, profile_text, triage_provider,
                batch_size=cfg.batch_size, effort=cfg.triage_effort,
                on_progress=lambda done, total: say("triage", f"{done}/{total}"),
                on_reply=lambda text, n_ok, n: note("triage_reply", parsed=n_ok, items=n, text=text[:1500]),
                feedback=feedback, min_score=cfg.min_score,
            )
            usage.add(t_usage)
        except Exception as e:  # noqa: BLE001 - keep everything rather than lose the week
            errors.append(f"triage failed: {type(e).__name__}: {e}")
            say("triage", f"failed ({e}); keeping all new items")
            scored = [Triaged(item=it, score=None, topic=it.topic) for it in new_items]
    kept = [t for t in scored if t.score is None or t.score >= cfg.min_score]
    kept.sort(key=lambda t: (t.effective_score(), t.item.published or ""), reverse=True)
    stats["untriaged"] = sum(1 for t in kept if t.score is None)
    overflow = kept[cfg.max_items :]
    kept = kept[: cfg.max_items]
    say("triage", f"{len(kept)} kept of {len(scored)} (threshold {cfg.min_score})" + (f", {len(overflow)} below the cut" if overflow else ""))
    note("triage", kept=len(kept), overflow=len(overflow), untriaged=stats["untriaged"],
         scores=[{"title": t.item.title[:80], "score": t.score, "topic": t.topic} for t in scored])

    # 4. synthesise
    themes: list[Theme] = []
    synth_error: str | None = None
    if kept and provider is not None and not no_synth:
        say("synth", f"grouping {len(kept)} items into themes with {model_label or provider.model}")
        themes, s_usage, synth_error = synthesize_themes(kept, cfg.topics, profile_text, provider, effort=cfg.synth_effort)
        usage.add(s_usage)
        if synth_error:
            errors.append(synth_error)
        say("synth", f"{len(themes)} themes" + (f" ({synth_error})" if synth_error else ""))
    note("synth", themes=[{"title": t.title, "items": t.items} for t in themes], error=synth_error)

    # 5. write and mark
    md = render_digest(
        date=today, since=since.date().isoformat(), kept=kept, themes=themes, reports=reports,
        stats=stats, model=model_label or (provider.model if provider else "none"), min_score=cfg.min_score,
        synth_error=synth_error, overflow=overflow, topics=cfg.topics,
    )
    path: Path | None = None
    if not dry_run:
        path = digest_path(root / cfg.digest_dir, today, out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(md)
        store.mark(new_items, digest=path.name, details=triage_details(kept, overflow, scored, cfg.min_score))
        say("write", f"{path} · {len(new_items)} items marked seen")
    else:
        say("write", "dry run: nothing written, nothing marked seen")

    return WatchResult(
        path=path, markdown=md, collected=stats["collected"], deduped=dropped, already_seen=already_seen,
        new=len(new_items), kept=len(kept), themes=themes, reports=reports, usage=usage,
        seconds=time.monotonic() - started, dry_run=dry_run, errors=errors,
    )


def triage_details(kept: list[Triaged], overflow: list[Triaged], scored: list[Triaged], min_score: int) -> dict[str, dict[str, Any]]:
    """Per-item record for the seen-table: digest position and why, so feedback can refer to [n]."""
    details: dict[str, dict[str, Any]] = {}
    for rank, t in enumerate(kept, start=1):
        details[t.item.key()] = {"score": t.score, "topic": t.topic, "why": t.why, "rank": rank, "status": "kept"}
    for t in overflow:
        details.setdefault(t.item.key(), {"score": t.score, "topic": t.topic, "why": t.why, "rank": 0, "status": "overflow"})
    for t in scored:
        status = "untriaged" if t.score is None else ("dropped" if t.score < min_score else "overflow")
        details.setdefault(t.item.key(), {"score": t.score, "topic": t.topic, "why": t.why, "rank": 0, "status": status})
    return details


def _report_line(r: SourceReport) -> str:
    if r.error:
        return f"{r.spec.label()}: failed ({r.error})"
    return f"{r.spec.label()}: {r.count} items ({r.seconds:.1f}s)"
