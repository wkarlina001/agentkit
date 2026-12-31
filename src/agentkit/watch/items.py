"""The unit the watcher works with, plus dedupe keys that survive URL and title variations."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_ARXIV_ID_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|^arxiv:)?(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?", re.IGNORECASE)
_DOI_RE = re.compile(r"(10\.\d{4,9}/[^\s\"'<>]+)", re.IGNORECASE)
_TRACKING_PARAMS = ("utm_", "fbclid", "gclid", "ref", "ref_src", "mc_cid", "mc_eid", "source")


@dataclass
class Item:
    title: str
    url: str
    source: str  # arxiv | semantic_scholar | openalex | rss | hn | github
    source_name: str = ""
    topic: str = ""
    published: str = ""  # YYYY-MM-DD when known
    summary: str = ""
    authors: list[str] = field(default_factory=list)
    doi: str | None = None
    arxiv_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def key(self) -> str:
        return dedupe_key(self)

    def short_source(self) -> str:
        names = {
            "arxiv": "arXiv",
            "semantic_scholar": "Semantic Scholar",
            "openalex": "OpenAlex",
            "rss": self.source_name or "RSS",
            "hn": "Hacker News",
            "github": "GitHub",
        }
        return names.get(self.source, self.source)


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    d = doi.strip()
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", d, flags=re.IGNORECASE)
    d = d.removeprefix("doi:").strip().rstrip(".").lower()
    return d or None


def arxiv_id_from(text: str | None) -> str | None:
    if not text:
        return None
    m = _ARXIV_ID_RE.search(text)
    return m.group(1).lower() if m else None


def normalize_url(url: str) -> str:
    """Scheme-less, host-lowercased URL without tracking parameters, fragments or trailing slash."""
    if not url:
        return ""
    parts = urlsplit(url.strip())
    host = parts.netloc.lower().removeprefix("www.")
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not k.lower().startswith(_TRACKING_PARAMS)]
    path = re.sub(r"/+$", "", parts.path) or ""
    return urlunsplit(("", host, path, urlencode(query), "")).lstrip("/")


def normalize_title(title: str) -> str:
    t = re.sub(r"[^a-z0-9 ]+", " ", title.lower())
    return re.sub(r"\s+", " ", t).strip()


def dedupe_key(item: Item) -> str:
    doi = normalize_doi(item.doi)
    if doi:
        return f"doi:{doi}"
    aid = item.arxiv_id or arxiv_id_from(item.url)
    if aid:
        return f"arxiv:{aid}"
    if item.url:
        m = _DOI_RE.search(item.url) if "doi.org" in item.url.lower() else None
        if m:
            return f"doi:{normalize_doi(m.group(1))}"
        norm = normalize_url(item.url)
        if norm:
            return f"url:{norm}"
    digest = hashlib.sha1(normalize_title(item.title).encode()).hexdigest()[:16]
    return f"title:{digest}"


def dedupe(items: list[Item]) -> tuple[list[Item], int]:
    """Keep the first item per key; later copies add their source to `extra['also']`.

    A second pass merges items whose normalised titles match, so the same paper
    seen as a DOI from one source and a URL from another collapses too.
    """
    by_key: dict[str, Item] = {}
    by_title: dict[str, Item] = {}
    dropped = 0
    for it in items:
        k = it.key()
        tk = normalize_title(it.title)
        existing = by_key.get(k) or (by_title.get(tk) if len(tk) >= 20 else None)
        if existing is not None:
            dropped += 1
            also = existing.extra.setdefault("also", [])
            label = it.short_source()
            if label not in also and label != existing.short_source():
                also.append(label)
            if not existing.summary and it.summary:
                existing.summary = it.summary
            if not existing.published and it.published:
                existing.published = it.published
            continue
        by_key[k] = it
        if len(tk) >= 20:
            by_title.setdefault(tk, it)
    return list(by_key.values()), dropped
