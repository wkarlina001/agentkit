"""On-demand deep research: plan queries, search the web and arXiv, read pages, write a cited brief.

A fixed pipeline rather than a free tool loop: it is predictable on small local models
and every claim in the brief is checked against the numbered sources it cites.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from urllib.parse import urlsplit
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ..llm.base import Message, Provider, Usage
from ..rag.answer import check_citations
from .config import DEFAULT_DEMOTE_DOMAINS, DEFAULT_PREFER_DOMAINS, SourceSpec
from .digest import slugify
from .fetch import fetch_page
from .items import Item, dedupe, dedupe_key, normalize_title
from .seen import SeenStore
from .sources import fetch_arxiv, lookup_abstract, make_client, since_datetime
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

SYSTEM_GAPS = """You review research in progress. Given the question and the sources read so far, decide what
the question still needs that the sources do not cover: missing angles, unverified claims, a
named system or paper that should be read directly, more recent work. Then write up to 3 new
search queries (3 to 7 keywords each, different from the ones already run) that would fill the
gaps. If the sources already suffice, return empty lists. JSON only:
{"gaps": ["..."], "queries": ["..."]}"""

GAPS_SCHEMA = {
    "title": "gaps",
    "type": "object",
    "properties": {
        "gaps": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "queries": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
    "required": ["gaps", "queries"],
}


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
    rounds: int = 1
    gaps: list[str] = field(default_factory=list)

    def markdown(self) -> str:
        lines = [f"# Research brief: {self.question}", ""]
        rounds = f" · {self.rounds} rounds" if self.rounds > 1 else ""
        lines.append(f"_{datetime.now(UTC).date().isoformat()}{rounds} · queries: {'; '.join(self.queries)}_")
        if self.gaps:
            lines.append(f"_Gaps pursued after the first round: {'; '.join(self.gaps)}_")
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


WEB_BACKENDS_ENV = "AGENTKIT_SEARCH_BACKENDS"
DEFAULT_WEB_BACKENDS = ("auto", "google", "yahoo", "bing", "yandex")


class WebSearchError(RuntimeError):
    """Every search backend failed; the message names what went wrong."""


def web_backends() -> list[str]:
    """Backends to try in order: AGENTKIT_SEARCH_BACKENDS (comma-separated) or the default list."""
    names = [b.strip() for b in os.environ.get(WEB_BACKENDS_ENV, "").split(",") if b.strip()]
    return names or list(DEFAULT_WEB_BACKENDS)


def _ddgs_text(query: str, max_results: int, backend: str) -> list[dict]:
    from ddgs import DDGS

    return DDGS(timeout=15).text(query, max_results=max_results, backend=backend) or []


def _short_error(e: Exception) -> str:
    msg = " ".join(str(e).split())
    msg = re.sub(r"\?q=[^)\s]*", "?q=…", msg)
    return msg[:160]


def search_web(query: str, max_results: int = 5) -> list[Item]:
    """Web search through ddgs (no key, no account). Backends are tried in order until one answers.

    Returns an empty list when every backend answered with no results; raises WebSearchError when
    they failed, so the caller can say why instead of showing an empty result.
    """
    errors: list[str] = []
    for backend in web_backends():
        try:
            rows = _ddgs_text(query, max_results, backend)
        except Exception as e:  # noqa: BLE001 - providers fail in many ways; we try the next one
            errors.append(f"{backend}: {_short_error(e)}")
            continue
        items = []
        for r in rows:
            url = r.get("href") or r.get("url") or ""
            if not url:
                continue
            items.append(Item(title=(r.get("title") or "").strip(), url=url, source="web", summary=(r.get("body") or "").strip()))
        if items:
            return items
    if not errors:
        return []
    hint = ""
    if any("certificate" in e.lower() for e in errors):
        hint = f" (a TLS check failed: this network blocks or intercepts that search host; set {WEB_BACKENDS_ENV}=google,yahoo to skip it)"
    raise WebSearchError("; ".join(errors[-3:]) + hint)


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
    exclude: set[str] | None = None,
    start: int = 1,
    prefer_domains: list[str] | None = None,
    demote_domains: list[str] | None = None,
) -> tuple[list[ResearchSource], list[str]]:
    """Search, pick up to max_sources new items and read them; numbering starts at `start`.

    Web results are ordered by host: preferred domains first (publishers, authorities), demoted
    ones last (mirrors that block bots), search rank within each tier. A page that cannot be read
    is replaced by the paper's abstract from OpenAlex or Semantic Scholar when the title is found
    there, else by the search snippet. `exclude` holds the keys of sources already held (see
    source_keys), so a paper reached through another URL form in a later round is not read twice.
    """
    say = on_progress or (lambda stage, msg: None)
    prefer = DEFAULT_PREFER_DOMAINS if prefer_domains is None else prefer_domains
    demote = DEFAULT_DEMOTE_DOMAINS if demote_domains is None else demote_domains
    notes: list[str] = []
    found: list[Item] = []
    for q in queries:
        if use_web:
            try:
                hits = search_web(q, per_query)
            except WebSearchError as e:
                hits = []
                notes.append(f"web search failed for '{q}': {e}")
            else:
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
    if exclude:
        unique = [i for i in unique if i.key() not in exclude and f"ntitle:{normalize_title(i.title)}" not in exclude]
    # Interleave web and arXiv so one kind cannot crowd out the other.
    web = sorted((i for i in unique if i.source == "web"), key=lambda i: domain_rank(i.url, prefer, demote))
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
            n = start + len(sources)
            if it.source == "arxiv":
                sources.append(ResearchSource(n=n, title=it.title, url=it.url, kind="arxiv", excerpt=trim(it.summary, excerpt_chars), published=it.published))
                continue
            page = fetch_page(it.url, client=client, cache=cache, max_chars=excerpt_chars)
            kind, url, title, published, tail = "web", it.url, page.title or it.title, it.published, ""
            if page.ok():
                excerpt = page.text
            else:
                why = page.error or "empty page"
                try:
                    rec = lookup_abstract(it.title, client)
                except Exception:  # noqa: BLE001 - the lookup is best effort
                    rec = None
                if rec is not None and rec.summary:
                    kind, url, title, published = "abstract", rec.url or it.url, it.title, rec.published or it.published
                    excerpt = f"Abstract (from {rec.short_source()}; the page itself could not be read): {rec.summary}"
                    tail = f" → abstract from {rec.short_source()}"
                    notes.append(f"could not read {it.url} ({why}); used the abstract from {rec.short_source()}")
                else:
                    excerpt = it.summary
                    notes.append(f"could not read {it.url} ({why}); used the search snippet")
            sources.append(ResearchSource(n=n, title=title, url=url, kind=kind, excerpt=trim(excerpt, excerpt_chars), published=published, error=page.error))
            say("read", f"[{n}] {it.url}" + (" (cached)" if page.from_cache else "") + (f" — {page.error}" if page.error else "") + tail)
    return sources, notes


def domain_rank(url: str, prefer: list[str], demote: list[str]) -> int:
    """0 for a preferred host, 2 for a demoted one, 1 otherwise; hosts match on suffix."""
    host = (urlsplit(url).netloc or "").lower().removeprefix("www.")
    if any(host == d or host.endswith("." + d) for d in prefer):
        return 0
    if any(host == d or host.endswith("." + d) for d in demote):
        return 2
    return 1


def source_keys(sources: list[ResearchSource]) -> set[str]:
    """Dedupe keys (DOI, arXiv id, normalised URL) and normalised titles of sources already held."""
    keys: set[str] = set()
    for s in sources:
        keys.add(dedupe_key(Item(title=s.title, url=s.url, source=s.kind)))
        tk = normalize_title(s.title)
        if len(tk) >= 20:
            keys.add(f"ntitle:{tk}")
    return keys


def find_gaps(question: str, sources: list[ResearchSource], queries_run: list[str], provider: Provider, *, effort: str | None = "none") -> tuple[list[str], list[str], Usage]:
    """What the sources so far leave open, and new queries to close it. Empty queries mean: enough."""
    body = "\n\n".join(f"[{s.n}] {s.label()}\n{trim(s.excerpt, 500)}" for s in sources) or "(no sources yet)"
    user = (
        f"Question: {question}\n\nQueries already run: {'; '.join(queries_run)}\n\nSources so far:\n\n{body}\n\nJSON with gaps and new queries:"
    )
    try:
        resp = provider.complete(system=SYSTEM_GAPS, messages=[Message(role="user", content=user)], effort=effort, json_schema=GAPS_SCHEMA, max_tokens=400)
    except Exception:  # noqa: BLE001 - a failed review just ends the rounds
        return [], [], Usage()
    data = extract_json(resp.text)
    if not isinstance(data, dict):
        return [], [], resp.usage
    gaps = [str(g).strip() for g in (data.get("gaps") or []) if str(g).strip()][:4]
    seen = {q.lower() for q in queries_run}
    queries = []
    for q in data.get("queries") or []:
        q = str(q).strip()
        if q and q.lower() not in seen:
            queries.append(q)
            seen.add(q.lower())
    return gaps, queries[:3], resp.usage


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
    rounds: int = 1,
    prefer_domains: list[str] | None = None,
    demote_domains: list[str] | None = None,
) -> ResearchResult:
    """One round: plan, search, read, write. More rounds: after each round the model names what is
    still missing and writes new queries; the extra sources join the brief (up to half of
    max_sources per extra round). Excerpts are re-trimmed so the final prompt fits the window."""
    say = on_progress or (lambda stage, msg: None)
    started = time.monotonic()
    usage = Usage()

    say("plan", "writing search queries")
    queries, u = plan_queries(question, provider, effort=effort)
    usage.add(u)
    say("plan", "; ".join(queries))

    ctx = provider.capabilities.context_window
    budget_chars = ctx * 0.55 * 4 - 6000
    excerpt_chars = int(max(1200, min(3500, budget_chars / max(1, max_sources))))
    sources, notes = gather(
        queries, max_sources=max_sources, use_web=use_web, use_arxiv=use_arxiv,
        cache=cache, excerpt_chars=excerpt_chars, on_progress=say,
        prefer_domains=prefer_domains, demote_domains=demote_domains,
    )
    say("gather", f"{len(sources)} sources")

    gaps_all: list[str] = []
    rounds_done = 1
    for _ in range(2, max(1, rounds) + 1):
        say("review", "checking what the sources leave open")
        gaps, new_queries, u = find_gaps(question, sources, queries, provider)
        usage.add(u)
        if not new_queries:
            say("review", "sources suffice; no further round")
            break
        rounds_done += 1
        gaps_all += gaps
        say("review", ("gaps: " + "; ".join(gaps) + " · " if gaps else "") + "new queries: " + "; ".join(new_queries))
        more, more_notes = gather(
            new_queries, max_sources=max(2, max_sources // 2), use_web=use_web, use_arxiv=use_arxiv, cache=cache,
            excerpt_chars=excerpt_chars, on_progress=say, exclude=source_keys(sources), start=len(sources) + 1,
            prefer_domains=prefer_domains, demote_domains=demote_domains,
        )
        sources += more
        notes += more_notes
        queries += new_queries
        say("gather", f"round {rounds_done}: {len(more)} more sources ({len(sources)} total)")
    if len(sources) > max_sources:  # keep the final prompt inside the window
        per = int(max(900, budget_chars / len(sources)))
        for s in sources:
            s.excerpt = trim(s.excerpt, per)

    say("write", f"drafting the brief with {provider.model}")
    text, cited, dropped, u = write_brief(question, sources, provider, profile_text=profile_text, effort=effort)
    usage.add(u)
    if dropped:
        notes.append(f"dropped citations to non-existent sources: {dropped}")

    result = ResearchResult(
        question=question, text=text, sources=sources, cited=cited, dropped=dropped,
        queries=queries, usage=usage, seconds=time.monotonic() - started, notes=notes,
        rounds=rounds_done, gaps=gaps_all,
    )
    if save and root is not None:
        path = out or (root / "digests" / "research" / f"{datetime.now(UTC).date().isoformat()}-{slugify(question)}.md")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result.markdown())
        result.path = path
    return result
