"""On-demand deep research: plan queries, search the web and arXiv, read pages, write a cited brief.

A fixed pipeline rather than a free tool loop: it is predictable on small local models
and every claim in the brief is checked against the numbered sources it cites.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ..llm.base import Message, Provider, Usage
from ..rag.answer import check_citations
from .config import SourceSpec
from .digest import slugify
from .fetch import fetch_page
from .items import Item, dedupe
from .seen import SeenStore
from .sources import fetch_arxiv, make_client, since_datetime
from .triage import extract_json, trim

SYSTEM_PLAN = """You plan web research for one user. Given a question, write 3 to 5 search queries that
together cover it: different angles, synonyms and the most specific technical terms. Each query is
3 to 7 keywords as you would type into a search engine, not a sentence and not a request for
"papers" or "arXiv" (academic sources are searched automatically). Reply with a JSON array of
strings only."""

SYSTEM_BRIEF = """You write a research brief for one user from numbered sources. Use only the sources given.
Structure, in Markdown:
## Summary
3 to 6 sentences answering the question. Cite every sentence with source numbers like [2] or [1][4].
## Findings
4 to 8 bullets, each a concrete finding with its citation(s).
## Confidence and gaps
2 to 4 sentences: how strong the evidence is, what the sources disagree on or do not cover,
and what to check next.
Rules: cite only numbers that exist; never invent names, numbers or results; if the sources do not
answer the question, say so under Summary."""


@dataclass
class ResearchSource:
    n: int
    title: str
    url: str
    kind: str  # web | arxiv
    excerpt: str
    published: str = ""
    error: str | None = None

    def label(self) -> str:
        date = f", {self.published}" if self.published else ""
        return f"{self.title or self.url} ({self.kind}{date})"


@dataclass
class ResearchResult:
    question: str
    text: str
    sources: list[ResearchSource]
    cited: list[int]
    dropped: list[int]
    queries: list[str]
    usage: Usage
    seconds: float
    path: Path | None = None
    notes: list[str] = field(default_factory=list)

    def markdown(self) -> str:
        lines = [f"# Research brief: {self.question}", ""]
        lines.append(f"_{datetime.now(UTC).date().isoformat()} · queries: {'; '.join(self.queries)}_")
        lines += ["", self.text.strip(), "", "## Sources", ""]
        for s in self.sources:
            mark = "" if s.n in self.cited else " (not cited)"
            lines.append(f"- [{s.n}] [{s.title or s.url}]({s.url}) — {s.kind}" + (f", {s.published}" if s.published else "") + mark)
        if self.notes:
            lines += ["", "_Notes: " + "; ".join(self.notes) + "_"]
        lines.append("")
        return "\n".join(lines)


Progress = Callable[[str, str], None]


# ------------------------------------------------------------------------ steps


def plan_queries(question: str, provider: Provider, *, n: int = 4, effort: str | None = None) -> tuple[list[str], Usage]:
    resp = provider.complete(
        system=SYSTEM_PLAN,
        messages=[Message(role="user", content=f"Question: {question}\n\nJSON array of {n} queries:")],
        effort=effort,
    )
    data = extract_json(resp.text)
    queries: list[str] = []
    if isinstance(data, dict):
        data = data.get("queries") or list(data.values())
    if isinstance(data, list):
        for q in data:
            if isinstance(q, str) and q.strip() and q.strip().lower() not in {x.lower() for x in queries}:
                queries.append(q.strip())
    return (queries[:n] or [question]), resp.usage


def search_web(query: str, max_results: int = 5) -> list[Item]:
    """DuckDuckGo via ddgs; no key, no account. Returns empty on any provider error."""
    try:
        from ddgs import DDGS

        rows = DDGS().text(query, max_results=max_results) or []
    except Exception:  # noqa: BLE001 - search providers fail in many ways; the brief notes it
        return []
    items = []
    for r in rows:
        url = r.get("href") or r.get("url") or ""
        if not url:
            continue
        items.append(Item(title=(r.get("title") or "").strip(), url=url, source="web", summary=(r.get("body") or "").strip()))
    return items


def search_arxiv(query: str, max_results: int = 5, days: int = 3650) -> list[Item]:
    spec = SourceSpec(kind="arxiv", name="arXiv", query=_arxiv_terms(query), max=max_results)
    with make_client() as client:
        return fetch_arxiv(spec, since_datetime(days), client)


def _arxiv_terms(query: str) -> str:
    words = [w for w in query.replace('"', "").split() if len(w) > 2]
    return " AND ".join(f"all:{w}" for w in words[:6]) or f"all:{query}"


def gather(
    queries: list[str],
    *,
    max_sources: int = 8,
    per_query: int = 5,
    use_web: bool = True,
    use_arxiv: bool = True,
    cache: SeenStore | None = None,
    excerpt_chars: int = 2500,
    on_progress: Progress | None = None,
) -> tuple[list[ResearchSource], list[str]]:
    say = on_progress or (lambda stage, msg: None)
    notes: list[str] = []
    found: list[Item] = []
    for q in queries:
        if use_web:
            hits = search_web(q, per_query)
            if not hits:
                notes.append(f"web search returned nothing for '{q}'")
            found.extend(hits)
            say("search", f"web '{q}': {len(hits)} results")
        if use_arxiv:
            try:
                hits = search_arxiv(q, per_query)
            except Exception as e:  # noqa: BLE001
                hits = []
                notes.append(f"arXiv failed for '{q}': {e}")
            found.extend(hits)
            say("search", f"arxiv '{q}': {len(hits)} results")
    unique, _ = dedupe(found)
    # Interleave web and arXiv so one kind cannot crowd out the other.
    web = [i for i in unique if i.source == "web"]
    arx = [i for i in unique if i.source == "arxiv"]
    ordered: list[Item] = []
    while (web or arx) and len(ordered) < max_sources:
        if web:
            ordered.append(web.pop(0))
        if arx and len(ordered) < max_sources:
            ordered.append(arx.pop(0))

    sources: list[ResearchSource] = []
    with make_client() as client:
        for it in ordered:
            n = len(sources) + 1
            if it.source == "arxiv":
                sources.append(ResearchSource(n=n, title=it.title, url=it.url, kind="arxiv", excerpt=trim(it.summary, excerpt_chars), published=it.published))
                continue
            page = fetch_page(it.url, client=client, cache=cache, max_chars=excerpt_chars)
            if not page.ok():
                notes.append(f"could not read {it.url} ({page.error or 'empty page'}); used the search snippet")
                excerpt = it.summary
            else:
                excerpt = page.text
            sources.append(ResearchSource(n=n, title=page.title or it.title, url=it.url, kind="web", excerpt=trim(excerpt, excerpt_chars), published=it.published, error=page.error))
            say("read", f"[{n}] {it.url}" + (" (cached)" if page.from_cache else "") + (f" — {page.error}" if page.error else ""))
    return sources, notes


def write_brief(question: str, sources: list[ResearchSource], provider: Provider, *, profile_text: str = "", effort: str | None = None) -> tuple[str, list[int], list[int], Usage]:
    if not sources:
        return "## Summary\nNo sources could be gathered, so the question cannot be answered from research.", [], [], Usage()
    system = SYSTEM_BRIEF + (f"\n\n## About the user\n{profile_text}" if profile_text else "")
    body = "\n\n".join(f"[{s.n}] {s.label()}\n{s.url}\n{s.excerpt}" for s in sources)
    user = f"Question: {question}\n\nSources:\n\n{body}\n\nWrite the brief."
    resp = provider.complete(system=system, messages=[Message(role="user", content=user)], effort=effort)
    text, cited, dropped = check_citations(resp.text, {s.n for s in sources})
    return text, cited, dropped, resp.usage


def deep_research(
    question: str,
    provider: Provider,
    *,
    root: Path | None = None,
    profile_text: str = "",
    max_sources: int = 8,
    use_web: bool = True,
    use_arxiv: bool = True,
    cache: SeenStore | None = None,
    out: Path | None = None,
    save: bool = True,
    effort: str | None = None,
    on_progress: Progress | None = None,
) -> ResearchResult:
    say = on_progress or (lambda stage, msg: None)
    started = time.monotonic()
    usage = Usage()

    say("plan", "writing search queries")
    queries, u = plan_queries(question, provider, effort=effort)
    usage.add(u)
    say("plan", "; ".join(queries))

    ctx = provider.capabilities.context_window
    excerpt_chars = int(max(1200, min(3500, (ctx * 0.55 * 4 - 6000) / max(1, max_sources))))
    sources, notes = gather(
        queries, max_sources=max_sources, use_web=use_web, use_arxiv=use_arxiv,
        cache=cache, excerpt_chars=excerpt_chars, on_progress=say,
    )
    say("gather", f"{len(sources)} sources")

    say("write", f"drafting the brief with {provider.model}")
    text, cited, dropped, u = write_brief(question, sources, provider, profile_text=profile_text, effort=effort)
    usage.add(u)
    if dropped:
        notes.append(f"dropped citations to non-existent sources: {dropped}")

    result = ResearchResult(
        question=question, text=text, sources=sources, cited=cited, dropped=dropped,
        queries=queries, usage=usage, seconds=time.monotonic() - started, notes=notes,
    )
    if save and root is not None:
        path = out or (root / "digests" / "research" / f"{datetime.now(UTC).date().isoformat()}-{slugify(question)}.md")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result.markdown())
        result.path = path
    return result
