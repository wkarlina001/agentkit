"""Source adapters: arXiv, Semantic Scholar, OpenAlex, RSS/Atom, Hacker News, GitHub.

Parsing is separate from fetching so the parsers are unit-testable offline.
No personal data is sent: a generic User-Agent, and optional API keys only from
environment variables (S2_API_KEY, OPENALEX_API_KEY, OPENALEX_MAILTO, GITHUB_TOKEN).
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import feedparser
import httpx

from .config import SourceSpec
from .items import Item, normalize_doi, normalize_title

USER_AGENT = "agentkit/0.1 (local research digest)"
ARXIV_API = "https://export.arxiv.org/api/query"
S2_API = "https://api.semanticscholar.org/graph/v1/paper/search"
OPENALEX_API = "https://api.openalex.org/works"
HN_API = "https://hn.algolia.com/api/v1/search_by_date"
GITHUB_API = "https://api.github.com/search/repositories"
ARXIV_MIN_INTERVAL = 3.0  # seconds between arXiv API calls, per their terms

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_last_arxiv_call = 0.0


class SourceError(Exception):
    """A source could not be read; the digest reports it and the run continues."""


@dataclass
class SourceReport:
    spec: SourceSpec
    count: int = 0
    error: str | None = None
    seconds: float = 0.0


def make_client(timeout: float = 25.0) -> httpx.Client:
    return httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT})


# ----------------------------------------------------------------------- helpers


def strip_html(text: str | None) -> str:
    if not text:
        return ""
    return _WS_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", text))).strip()


def _struct_to_dt(st: Any) -> datetime | None:
    try:
        return datetime(*st[:6], tzinfo=UTC) if st else None
    except (TypeError, ValueError):
        return None


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    v = value.strip().replace("Z", "+00:00")
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(v, fmt)
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(v)
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _date(dt: datetime | None) -> str:
    return dt.date().isoformat() if dt else ""


def _recent(dt: datetime | None, since: datetime | None) -> bool:
    """Items without a date are kept: the seen-table will stop them after the first run."""
    return dt is None or since is None or dt >= since


def _get(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str] | None = None,
    *,
    retries: int = 1,
    backoff: float = 5.0,
    timeout: float | None = None,
) -> httpx.Response:
    """GET with one retry on timeouts, 429 and 5xx; other 4xx fail at once."""
    attempt = 0
    while True:
        try:
            r = client.get(url, params=params, headers=headers, timeout=timeout or client.timeout)
        except httpx.HTTPError as e:
            if attempt < retries:
                attempt += 1
                time.sleep(backoff)
                continue
            raise SourceError(f"network error: {e}") from e
        if (r.status_code == 429 or r.status_code >= 500) and attempt < retries:
            attempt += 1
            time.sleep(backoff)
            continue
        if r.status_code == 429:
            raise SourceError("rate limited (HTTP 429)")
        if r.status_code >= 400:
            raise SourceError(f"HTTP {r.status_code}: {r.text[:120]}")
        return r


def _get_json(client: httpx.Client, url: str, params: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
    r = _get(client, url, params, headers)
    try:
        return r.json()
    except json.JSONDecodeError as e:
        raise SourceError(f"invalid JSON: {e}") from e


# ------------------------------------------------------------------------- arXiv


def arxiv_query(spec: SourceSpec) -> str:
    q = spec.query.strip()
    if spec.categories:
        cats = " OR ".join(f"cat:{c}" for c in spec.categories)
        q = f"({cats}) AND ({q})" if q else f"({cats})"
    return q


def parse_arxiv(text: str | bytes, *, topic: str = "", source_name: str = "", since: datetime | None = None) -> list[Item]:
    feed = feedparser.parse(text)
    items: list[Item] = []
    for e in feed.entries:
        published = _struct_to_dt(e.get("published_parsed")) or _struct_to_dt(e.get("updated_parsed"))
        if not _recent(published, since):
            continue
        raw_id = e.get("id", "")
        m = re.search(r"abs/([^v\s]+(?:v\d+)?)", raw_id)
        arxiv_id = re.sub(r"v\d+$", "", m.group(1)) if m else None
        doi = e.get("arxiv_doi")
        if not doi:
            for link in e.get("links", []):
                if link.get("title") == "doi":
                    doi = link.get("href")
        items.append(
            Item(
                title=_WS_RE.sub(" ", e.get("title", "")).strip(),
                url=f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else raw_id,
                source="arxiv",
                source_name=source_name,
                topic=topic,
                published=_date(published),
                summary=_WS_RE.sub(" ", e.get("summary", "")).strip(),
                authors=[a.get("name", "") for a in e.get("authors", []) if a.get("name")],
                doi=normalize_doi(doi),
                arxiv_id=arxiv_id,
                extra={"categories": [t.get("term") for t in e.get("tags", []) if t.get("term")]},
            )
        )
    return items


def fetch_arxiv(spec: SourceSpec, since: datetime, client: httpx.Client) -> list[Item]:
    global _last_arxiv_call
    wait = ARXIV_MIN_INTERVAL - (time.monotonic() - _last_arxiv_call)
    if wait > 0:
        time.sleep(wait)
    params = {
        "search_query": arxiv_query(spec),
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "max_results": spec.max,
        "start": 0,
    }
    try:
        # arXiv can take tens of seconds for broad queries and answers 429 to bursts.
        r = _get(client, ARXIV_API, params, retries=2, backoff=6.0, timeout=60.0)
    finally:
        _last_arxiv_call = time.monotonic()
    return parse_arxiv(r.content, topic=spec.topic, source_name=spec.label(), since=since)


# -------------------------------------------------------------- Semantic Scholar


def parse_semantic_scholar(data: dict[str, Any], *, topic: str = "", source_name: str = "", since: datetime | None = None) -> list[Item]:
    items: list[Item] = []
    for p in data.get("data") or []:
        published = _parse_dt(p.get("publicationDate")) if p.get("publicationDate") else None
        if not _recent(published, since):
            continue
        ext = p.get("externalIds") or {}
        aid = ext.get("ArXiv")
        url = p.get("url") or (f"https://arxiv.org/abs/{aid}" if aid else "")
        items.append(
            Item(
                title=(p.get("title") or "").strip(),
                url=url,
                source="semantic_scholar",
                source_name=source_name,
                topic=topic,
                published=_date(published) or (str(p.get("year")) if p.get("year") else ""),
                summary=(p.get("abstract") or "").strip(),
                authors=[a.get("name", "") for a in p.get("authors") or [] if a.get("name")],
                doi=normalize_doi(ext.get("DOI")),
                arxiv_id=aid.lower() if aid else None,
                extra={"venue": p.get("venue") or ""},
            )
        )
    return items


def fetch_semantic_scholar(spec: SourceSpec, since: datetime, client: httpx.Client) -> list[Item]:
    headers = {}
    key = os.environ.get("S2_API_KEY")
    if key:
        headers["x-api-key"] = key
    params = {
        "query": spec.query,
        "fields": "title,url,year,publicationDate,abstract,externalIds,authors,venue",
        "limit": min(spec.max, 100),
        "publicationDateOrYear": f"{since.date().isoformat()}:",
    }
    try:
        data = _get_json(client, S2_API, params, headers)
    except SourceError as e:
        if "429" not in str(e):
            raise
        time.sleep(2.5)  # the anonymous pool is shared; one retry, then give up
        try:
            data = _get_json(client, S2_API, params, headers)
        except SourceError:
            raise SourceError("rate limited (HTTP 429); set S2_API_KEY in .env for your own quota") from None
    return parse_semantic_scholar(data, topic=spec.topic, source_name=spec.label(), since=since)


# ---------------------------------------------------------------------- OpenAlex


def inverted_index_to_text(inv: dict[str, list[int]] | None) -> str:
    if not inv:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inv.items():
        positions.extend((i, word) for i in idxs)
    return " ".join(w for _, w in sorted(positions))


def parse_openalex(data: dict[str, Any], *, topic: str = "", source_name: str = "", since: datetime | None = None) -> list[Item]:
    items: list[Item] = []
    for w in data.get("results") or []:
        published = _parse_dt(w.get("publication_date"))
        if not _recent(published, since):
            continue
        loc = w.get("primary_location") or {}
        url = loc.get("landing_page_url") or w.get("doi") or w.get("id") or ""
        venue = ((loc.get("source") or {}).get("display_name")) or ""
        authors = [
            ((a.get("author") or {}).get("display_name") or "")
            for a in (w.get("authorships") or [])[:8]
        ]
        items.append(
            Item(
                title=(w.get("title") or w.get("display_name") or "").strip(),
                url=url,
                source="openalex",
                source_name=source_name,
                topic=topic,
                published=_date(published),
                summary=inverted_index_to_text(w.get("abstract_inverted_index")),
                authors=[a for a in authors if a],
                doi=normalize_doi(w.get("doi")),
                extra={"venue": venue, "type": w.get("type") or ""},
            )
        )
    return items


def fetch_openalex(spec: SourceSpec, since: datetime, client: httpx.Client) -> list[Item]:
    # title_and_abstract.search is far more precise than the full-text `search` parameter,
    # which matched gastronomy and genomics papers for an ATM query. Commas split filters.
    query = spec.query.replace(",", " ")
    params: dict[str, Any] = {
        "filter": f"title_and_abstract.search:{query},from_publication_date:{since.date().isoformat()}",
        "sort": "publication_date:desc",
        "per-page": min(spec.max, 100),
        "select": "id,doi,title,display_name,publication_date,primary_location,authorships,abstract_inverted_index,type",
    }
    if os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    if os.environ.get("OPENALEX_MAILTO"):
        params["mailto"] = os.environ["OPENALEX_MAILTO"]
    data = _get_json(client, OPENALEX_API, params)
    return parse_openalex(data, topic=spec.topic, source_name=spec.label(), since=since)


# ------------------------------------------------------------- lookup by title


def title_matches(a: str, b: str) -> bool:
    """Same paper, allowing for subtitles, punctuation and a truncated search-result title."""
    na, nb = normalize_title(a), normalize_title(b)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    ta, tb = set(na.split()), set(nb.split())
    return len(ta & tb) / max(1, len(ta | tb)) >= 0.8


def lookup_abstract(title: str, client: httpx.Client | None = None) -> Item | None:
    """Find a paper by title on OpenAlex, then Semantic Scholar, and return it with its abstract.

    Used when a publisher or mirror page cannot be read (HTTP 403 and the like). None when
    nothing with a matching title and an abstract is found, or both APIs fail.
    """
    clean = re.sub(r"[^\w\s-]", " ", title or "").strip()
    if len(clean) < 12:
        return None
    own = client is None
    client = client or make_client()
    try:
        params: dict[str, Any] = {
            "filter": f"title.search:{clean}",
            "per-page": 3,
            "select": "id,doi,title,display_name,publication_date,primary_location,authorships,abstract_inverted_index,type",
        }
        if os.environ.get("OPENALEX_API_KEY"):
            params["api_key"] = os.environ["OPENALEX_API_KEY"]
        if os.environ.get("OPENALEX_MAILTO"):
            params["mailto"] = os.environ["OPENALEX_MAILTO"]
        try:
            for it in parse_openalex(_get_json(client, OPENALEX_API, params)):
                if it.summary and title_matches(title, it.title):
                    return it
        except SourceError:
            pass
        headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else {}
        s2 = {"query": clean, "fields": "title,url,year,publicationDate,abstract,externalIds,authors,venue", "limit": 3}
        try:
            for it in parse_semantic_scholar(_get_json(client, S2_API, s2, headers)):
                if it.summary and title_matches(title, it.title):
                    return it
        except SourceError:
            pass
        return None
    finally:
        if own:
            client.close()


# --------------------------------------------------------------------------- RSS


def parse_rss(text: str | bytes, *, topic: str = "", source_name: str = "", since: datetime | None = None, limit: int = 50) -> list[Item]:
    feed = feedparser.parse(text)
    feed_title = source_name or strip_html(feed.feed.get("title", "")) or "RSS"
    items: list[Item] = []
    for e in feed.entries:
        published = _struct_to_dt(e.get("published_parsed")) or _struct_to_dt(e.get("updated_parsed"))
        if not _recent(published, since):
            continue
        summary = e.get("summary") or ""
        if not summary and e.get("content"):
            summary = e["content"][0].get("value", "")
        items.append(
            Item(
                title=strip_html(e.get("title", "")),
                url=e.get("link", ""),
                source="rss",
                source_name=feed_title,
                topic=topic,
                published=_date(published),
                summary=strip_html(summary)[:2000],
                authors=[a.get("name", "") for a in e.get("authors", []) if a.get("name")],
            )
        )
        if len(items) >= limit:
            break
    return items


def fetch_rss(spec: SourceSpec, since: datetime, client: httpx.Client) -> list[Item]:
    r = _get(client, spec.url, {}, {"Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*"})
    items = parse_rss(r.content, topic=spec.topic, source_name=spec.name, since=since, limit=spec.max)
    if not items and not feedparser.parse(r.content).entries:
        raise SourceError("no entries parsed (not a feed?)")
    return items


# ------------------------------------------------------------------- Hacker News


def parse_hn(data: dict[str, Any], *, topic: str = "", source_name: str = "") -> list[Item]:
    items: list[Item] = []
    for h in data.get("hits") or []:
        hn_url = f"https://news.ycombinator.com/item?id={h.get('objectID')}"
        points, comments = h.get("points") or 0, h.get("num_comments") or 0
        summary = f"{points} points, {comments} comments on Hacker News."
        if h.get("story_text"):
            summary += " " + strip_html(h["story_text"])[:600]
        items.append(
            Item(
                title=strip_html(h.get("title", "")),
                url=h.get("url") or hn_url,
                source="hn",
                source_name=source_name,
                topic=topic,
                published=_date(_parse_dt(h.get("created_at"))),
                summary=summary,
                authors=[h.get("author", "")] if h.get("author") else [],
                extra={"hn_url": hn_url, "points": points, "comments": comments},
            )
        )
    return items


def fetch_hn(spec: SourceSpec, since: datetime, client: httpx.Client) -> list[Item]:
    filters = [f"created_at_i>{int(since.timestamp())}"]
    min_points = int(spec.extra.get("min_points", 0) or 0)
    if min_points:
        filters.append(f"points>={min_points}")
    params = {"query": spec.query, "tags": "story", "numericFilters": ",".join(filters), "hitsPerPage": min(spec.max, 100)}
    data = _get_json(client, HN_API, params)
    return parse_hn(data, topic=spec.topic, source_name=spec.label())


# ------------------------------------------------------------------------ GitHub


def parse_github(data: dict[str, Any], *, topic: str = "", source_name: str = "") -> list[Item]:
    items: list[Item] = []
    for repo in data.get("items") or []:
        stars = repo.get("stargazers_count") or 0
        lang = repo.get("language") or ""
        desc = (repo.get("description") or "").strip()
        meta = f" ({stars} stars{', ' + lang if lang else ''})"
        items.append(
            Item(
                title=repo.get("full_name", ""),
                url=repo.get("html_url", ""),
                source="github",
                source_name=source_name,
                topic=topic,
                published=_date(_parse_dt(repo.get("created_at"))),
                summary=(desc or "No description.") + meta,
                authors=[(repo.get("owner") or {}).get("login", "")],
                extra={"stars": stars, "language": lang, "pushed_at": repo.get("pushed_at", ""), "topics": repo.get("topics") or []},
            )
        )
    return items


def fetch_github(spec: SourceSpec, since: datetime, client: httpx.Client) -> list[Item]:
    mode = spec.extra.get("mode", "created")  # created: new repos; pushed: recently active repos
    q = f"{spec.query} {mode}:>{since.date().isoformat()}"
    min_stars = int(spec.extra.get("min_stars", 0) or 0)
    if min_stars:
        q += f" stars:>={min_stars}"
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    params = {"q": q, "sort": "stars", "order": "desc", "per_page": min(spec.max, 100)}
    data = _get_json(client, GITHUB_API, params, headers)
    return parse_github(data, topic=spec.topic, source_name=spec.label())


# ----------------------------------------------------------------------- collect

FETCHERS: dict[str, Callable[[SourceSpec, datetime, httpx.Client], list[Item]]] = {
    "arxiv": fetch_arxiv,
    "semantic_scholar": fetch_semantic_scholar,
    "openalex": fetch_openalex,
    "rss": fetch_rss,
    "hn": fetch_hn,
    "github": fetch_github,
}


def since_datetime(days: int, now: datetime | None = None) -> datetime:
    return (now or datetime.now(UTC)) - timedelta(days=days)


def collect(
    sources: list[SourceSpec],
    since: datetime,
    *,
    client: httpx.Client | None = None,
    on_progress: Callable[[SourceReport], None] | None = None,
) -> tuple[list[Item], list[SourceReport]]:
    """Run every enabled source in order. Failures become reports, never exceptions."""
    own = client is None
    client = client or make_client()
    items: list[Item] = []
    reports: list[SourceReport] = []
    try:
        for spec in sources:
            if not spec.enabled:
                continue
            started = time.monotonic()
            report = SourceReport(spec=spec)
            try:
                got = FETCHERS[spec.kind](spec, since, client)
                for it in got:
                    if not it.topic:
                        it.topic = spec.topic
                items.extend(got)
                report.count = len(got)
            except SourceError as e:
                report.error = str(e)
            except Exception as e:  # noqa: BLE001 - one bad source must not stop the digest
                report.error = f"{type(e).__name__}: {e}"
            report.seconds = round(time.monotonic() - started, 2)
            reports.append(report)
            if on_progress:
                on_progress(report)
    finally:
        if own:
            client.close()
    return items, reports
