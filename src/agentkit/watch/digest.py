"""Group kept items into themes with a model, then render the digest as Markdown."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..llm.base import Message, Provider, Usage
from ..rag.answer import check_citations
from .config import Topic
from .sources import SourceReport
from .triage import Triaged, extract_json, render_topics, trim

SYSTEM_SYNTH = """You write the weekly research digest for one user. Group the numbered items into 2 to 6 themes
and summarise each theme faithfully from the item titles and summaries only. Never invent results,
numbers or claims that are not in the items. Every sentence in a theme summary must cite the items it
draws on with their numbers in square brackets, like [3] or [1][4]. Each item belongs to at most one
theme; leave out items that fit no theme. Reply with JSON only:
{"themes": [{"title": "<short theme title>", "summary": "<2-4 sentences with [n] citations>",
"so_what": "<one sentence on why this matters for the user's work>", "items": [1, 4]}]}"""


@dataclass
class Theme:
    title: str
    summary: str
    so_what: str
    items: list[int] = field(default_factory=list)


def _render_kept(kept: list[Triaged]) -> str:
    blocks = []
    for n, t in enumerate(kept, start=1):
        it = t.item
        head = f"[{n}] {it.title} — {it.short_source()}" + (f", {it.published}" if it.published else "")
        if t.why:
            head += f"\nTriage note: {t.why}"
        body = trim(it.summary, 500)
        blocks.append(f"{head}\n{body}" if body else head)
    return "\n\n".join(blocks)


def parse_themes(text: str, n_items: int) -> list[Theme]:
    data = extract_json(text)
    if isinstance(data, dict):
        data = data.get("themes") or data.get("items") or []
    if not isinstance(data, list):
        return []
    valid = set(range(1, n_items + 1))
    taken: set[int] = set()
    themes: list[Theme] = []
    for obj in data:
        if not isinstance(obj, dict):
            continue
        summary, cited, _dropped = check_citations(str(obj.get("summary") or ""), valid)
        declared: list[int] = []
        for v in obj.get("items") or []:
            try:
                declared.append(int(v))
            except (TypeError, ValueError):
                continue
        nums = [n for n in dict.fromkeys([*declared, *cited]) if n in valid and n not in taken]
        if not nums or not summary:
            continue
        taken.update(nums)
        themes.append(
            Theme(
                title=trim(str(obj.get("title") or "Theme"), 80),
                summary=summary,
                so_what=trim(str(obj.get("so_what") or ""), 300),
                items=nums,
            )
        )
    return themes


def synthesize_themes(
    kept: list[Triaged],
    topics: list[Topic],
    profile_text: str,
    provider: Provider,
    *,
    effort: str | None = None,
) -> tuple[list[Theme], Usage, str | None]:
    """Returns (themes, usage, error). On a parse failure the digest degrades to a plain list."""
    if not kept:
        return [], Usage(), None
    system = SYSTEM_SYNTH + "\n\nWatch topics:\n" + render_topics(topics)
    if profile_text:
        system += "\n\nAbout the user:\n" + profile_text
    user = f"Items ({len(kept)}):\n\n{_render_kept(kept)}\n\nJSON:"
    try:
        resp = provider.complete(system=system, messages=[Message(role="user", content=user)], effort=effort)
    except Exception as e:  # noqa: BLE001 - the digest still gets written without themes
        return [], Usage(), f"{type(e).__name__}: {e}"
    themes = parse_themes(resp.text, len(kept))
    error = None if themes else "the model returned no usable themes; listing items instead"
    return themes, resp.usage, error


# ------------------------------------------------------------------- rendering


def _item_line(n: int, t: Triaged) -> str:
    it = t.item
    meta = [it.short_source()]
    if it.published:
        meta.append(it.published)
    if it.extra.get("also"):
        meta.append("also " + ", ".join(it.extra["also"]))
    if t.score is not None:
        meta.append(f"score {t.score}")
    line = f"- **[{n}] [{it.title}]({it.url})** — {' · '.join(meta)}"
    if t.why:
        line += f"\n  {t.why}"
    return line


def render_by_topic(kept: list[Triaged], topics: list[Topic]) -> list[str]:
    """Every kept item once, under its top-level topic and sub-topic, in config order."""
    by_id = {t.id: t for t in topics}
    buckets: dict[str, list[int]] = {}
    unsorted: list[int] = []
    for n, t in enumerate(kept, start=1):
        tid = t.topic if t.topic in by_id else (t.item.topic if t.item.topic in by_id else "")
        (buckets.setdefault(tid, []) if tid else unsorted).append(n)
    lines: list[str] = []
    top_ids = {t.id for t in topics if not t.parent}
    for top in topics:
        if top.parent and top.parent in top_ids:
            continue
        subs = [(s, buckets.get(s.id, [])) for s in topics if s.parent == top.id]
        subs = [(s, nums) for s, nums in subs if nums]
        direct = buckets.get(top.id, [])
        if not direct and not subs:
            continue
        total = len(direct) + sum(len(nums) for _, nums in subs)
        lines += [f"### {top.name} ({total})", ""]
        for s, nums in subs:
            lines += [f"#### {s.name}", ""]
            lines += [_item_line(n, kept[n - 1]) for n in nums]
            lines.append("")
        if direct:
            if subs:
                lines += ["#### General", ""]
            lines += [_item_line(n, kept[n - 1]) for n in direct]
            lines.append("")
    if unsorted:
        lines += [f"### Unsorted ({len(unsorted)})", ""]
        lines += [_item_line(n, kept[n - 1]) for n in unsorted]
        lines.append("")
    return lines


def render_digest(
    *,
    date: str,
    since: str,
    kept: list[Triaged],
    themes: list[Theme],
    reports: list[SourceReport],
    stats: dict[str, Any],
    model: str,
    min_score: int,
    synth_error: str | None = None,
    overflow: list[Triaged] | None = None,
    topics: list[Topic] | None = None,
) -> str:
    lines = [f"# Field digest — {date}", ""]
    lines.append(
        f"Window {since} to {date} · {stats.get('collected', 0)} items from {stats.get('sources_ok', 0)} sources · "
        f"{stats.get('new', 0)} new · {len(kept)} kept (score ≥ {min_score}) · model {model}"
    )
    lines.append("")
    if not kept:
        lines += ["Nothing new passed triage this week.", ""]
    # With a topic list, every item is listed once under its topic and the themes only cite
    # numbers; without one (older callers), theme sections carry their items and the rest follow.
    grouped = bool(topics)
    in_theme: set[int] = set()
    if themes:
        lines += ["## Themes", ""]
        for k, th in enumerate(themes, start=1):
            lines += [f"### {k}. {th.title}", "", th.summary, ""]
            if th.so_what:
                lines += [f"**So what:** {th.so_what}", ""]
            if grouped:
                refs = ", ".join(f"[{n}] {trim(kept[n - 1].item.title, 60)}" for n in th.items if 1 <= n <= len(kept))
                if refs:
                    lines += [f"_Items: {refs}_", ""]
                continue
            for n in th.items:
                lines.append(_item_line(n, kept[n - 1]))
                in_theme.add(n)
            lines.append("")
    elif synth_error and kept:
        lines += [f"_Themes unavailable: {synth_error}_", ""]
    if grouped and kept:
        lines += ["## By topic", ""]
        lines += render_by_topic(kept, topics or [])
    else:
        rest = [n for n in range(1, len(kept) + 1) if n not in in_theme]
        if rest:
            lines += ["## Also new" if themes else "## New items", ""]
            for n in rest:
                lines.append(_item_line(n, kept[n - 1]))
            lines.append("")
    if overflow:
        lines += [f"## Below the cut ({len(overflow)} more above the threshold, not synthesised)", ""]
        for t in overflow:
            lines.append(f"- [{t.item.title}]({t.item.url}) — {t.item.short_source()}" + (f" · score {t.score}" if t.score is not None else ""))
        lines.append("")
    lines += ["## Sources", ""]
    for r in reports:
        label = r.spec.label()
        if r.error:
            lines.append(f"- {label}: failed ({r.error})")
        else:
            lines.append(f"- {label}: {r.count} items")
    if stats.get("untriaged"):
        lines.append(f"- {stats['untriaged']} items got no usable triage score and were kept for review")
    lines.append("")
    return "\n".join(lines)


def digest_path(dir: Path, date: str, out: Path | None = None) -> Path:
    if out is not None:
        return out
    dir.mkdir(parents=True, exist_ok=True)
    path = dir / f"{date}.md"
    n = 2
    while path.exists():
        path = dir / f"{date}-{n}.md"
        n += 1
    return path


def slugify(text: str, max_len: int = 60) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:max_len].rstrip("-") or "untitled"
