"""Paper notes: an arXiv link, a PDF or web URL, or a local file becomes a fixed-template
Markdown note under notes/papers/, indexed for the document agent.

Fetching and metadata are code; the model fills the template from the text and is held to
a JSON schema so every note has the same sections.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from ..llm.base import Message, Provider, Usage
from ..notes import dated_stem, frontmatter, index_paths, notes_dir, unique_path
from ..rag.ingest import IngestResult
from ..rag.parse import is_supported, parse_file
from ..watch.fetch import fetch_page
from ..watch.items import arxiv_id_from
from ..watch.seen import SeenStore
from ..watch.sources import ARXIV_API, USER_AGENT, parse_arxiv
from ..watch.triage import extract_json

SECTIONS = ("problem", "method", "data", "results", "limitations", "relevance")

NOTE_SCHEMA: dict[str, Any] = {
    "title": "paper_note",
    "type": "object",
    "properties": {
        "one_line": {"type": "string", "description": "The paper in one sentence"},
        "problem": {"type": "string"},
        "method": {"type": "string"},
        "data": {"type": "string"},
        "results": {"type": "string"},
        "limitations": {"type": "string"},
        "relevance": {"type": "string", "description": "Why it matters for the user's work"},
        "key_terms": {"type": "array", "items": {"type": "string"}},
        "tags": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "string", "description": "What the note could not establish from the text"},
    },
    "required": ["one_line", *SECTIONS, "key_terms", "tags", "confidence"],
}

SYSTEM_NOTE = """You write reading notes on research papers and technical articles for one user.
You get the text (possibly trimmed) and metadata. Fill every field from the text alone:
- one_line: the contribution in one sentence.
- problem, method, data, results, limitations: 2 to 5 sentences each, concrete (numbers, names of
  datasets, baselines, metrics as stated). Write "Not stated." when the text does not say.
- relevance: 1 to 3 sentences on what this means for the user's work and interests.
- key_terms: 4 to 8 technical terms a search would use.
- tags: 3 to 6 lowercase topic tags (e.g. "atm", "llm-agents", "speech-recognition").
- confidence: what you could not verify (missing sections, trimmed text, unclear claims).
Never invent numbers or results. Reply with JSON only."""


@dataclass
class SourceRef:
    kind: str  # arxiv | url | file
    text: str
    arxiv_id: str | None = None
    url: str = ""
    path: Path | None = None


@dataclass
class PaperMeta:
    title: str
    url: str
    authors: list[str] = field(default_factory=list)
    published: str = ""
    arxiv_id: str | None = None
    doi: str | None = None
    abstract: str = ""
    categories: list[str] = field(default_factory=list)
    source_kind: str = "url"


@dataclass
class PaperNoteResult:
    path: Path
    meta: PaperMeta
    fields: dict[str, Any]
    usage: Usage
    seconds: float
    indexed: IngestResult | None = None
    warnings: list[str] = field(default_factory=list)
    text_chars: int = 0
    trimmed: bool = False


# -------------------------------------------------------------------------- sources


def resolve_source(text: str) -> SourceRef:
    s = text.strip().strip("<>")
    if not s:
        raise ValueError("empty source")
    is_http = s.startswith(("http://", "https://"))
    aid = arxiv_id_from(s)
    # An arXiv id anywhere in an arxiv.org link or in a bare string; a non-arXiv URL that merely
    # contains digits (example.com/2605.29543.pdf) stays a plain URL.
    if aid and ("arxiv" in s.lower() or not is_http):
        local = Path(s).expanduser()
        if not is_http and local.exists():
            return SourceRef(kind="file", text=s, path=local.resolve())
        return SourceRef(kind="arxiv", text=s, arxiv_id=aid, url=f"https://arxiv.org/abs/{aid}")
    if is_http:
        return SourceRef(kind="url", text=s, url=s)
    p = Path(s).expanduser()
    if p.exists():
        return SourceRef(kind="file", text=s, path=p.resolve())
    raise ValueError(f"not an arXiv id, URL or existing file: {text}")


def arxiv_metadata(arxiv_id: str, client: httpx.Client | None = None) -> PaperMeta:
    own = client is None
    client = client or httpx.Client(timeout=30.0, follow_redirects=True, headers={"User-Agent": USER_AGENT})
    try:
        r = client.get(ARXIV_API, params={"id_list": arxiv_id, "max_results": 1})
    finally:
        if own:
            client.close()
    if r.status_code >= 400:
        raise RuntimeError(f"arXiv API returned HTTP {r.status_code}")
    items = parse_arxiv(r.content, since=None)
    if not items:
        raise RuntimeError(f"arXiv has no entry for {arxiv_id}")
    it = items[0]
    return PaperMeta(
        title=it.title,
        url=it.url,
        authors=it.authors,
        published=it.published,
        arxiv_id=it.arxiv_id or arxiv_id,
        doi=it.doi,
        abstract=it.summary,
        categories=list(it.extra.get("categories") or []),
        source_kind="arxiv",
    )


def load_source(ref: SourceRef, *, cache: SeenStore | None = None, client: httpx.Client | None = None) -> tuple[PaperMeta, str, list[str]]:
    """Return metadata, full text and warnings for a resolved source."""
    warnings: list[str] = []
    if ref.kind == "arxiv":
        assert ref.arxiv_id
        meta = arxiv_metadata(ref.arxiv_id, client)
        page = fetch_page(f"https://arxiv.org/pdf/{ref.arxiv_id}", client=client, cache=cache, max_chars=400_000)
        text = page.text if page.ok() else ""
        if not text:
            warnings.append(f"could not read the PDF ({page.error or 'empty'}); note written from the abstract only")
            text = meta.abstract
        return meta, text, warnings
    if ref.kind == "url":
        page = fetch_page(ref.url, client=client, cache=cache, max_chars=400_000)
        if not page.ok():
            raise RuntimeError(f"could not read {ref.url}: {page.error or 'no text'}")
        meta = PaperMeta(title=page.title or ref.url, url=ref.url, source_kind="url")
        return meta, page.text, warnings
    assert ref.path is not None
    if not is_supported(ref.path):
        raise ValueError(f"unsupported file type {ref.path.suffix}; use .pdf, .md or .txt")
    doc = parse_file(ref.path)
    text = "\n\n".join(p.text for p in doc.pages)
    meta = PaperMeta(title=doc.title or ref.path.stem, url=str(ref.path), source_kind="file")
    aid = arxiv_id_from(text[:3000])
    if aid:
        meta.arxiv_id = aid
    return meta, text, warnings


# ----------------------------------------------------------------------------- text


def text_budget(provider: Provider, reserve_tokens: int = 5500, chars_per_token: float = 3.2) -> int:
    """How many characters of paper fit next to the prompt and the reply."""
    ctx = int(getattr(provider.capabilities, "context_window", 32_768) or 32_768)
    return int(max(12_000, min(300_000, (ctx - reserve_tokens) * chars_per_token)))


def trim_text(text: str, max_chars: int) -> tuple[str, bool]:
    """Keep the head (abstract, introduction) and the tail (conclusion) of a long paper."""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= max_chars:
        return text, False
    head = int(max_chars * 0.7)
    tail = max_chars - head
    return f"{text[:head]}\n\n[... {len(text) - max_chars:,} characters omitted ...]\n\n{text[-tail:]}", True


# ---------------------------------------------------------------------------- model


def _fallback_fields(raw: str) -> dict[str, Any]:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    first = raw.splitlines()[0][:300] if raw else ""
    return {
        "one_line": first,
        "problem": raw,
        "method": "",
        "data": "",
        "results": "",
        "limitations": "",
        "relevance": "",
        "key_terms": [],
        "tags": [],
        "confidence": "The model did not return the structured note; the raw reply is kept under Problem.",
    }


def write_note_fields(
    text: str, meta: PaperMeta, provider: Provider, *, memory_profile: str = "", effort: str | None = None
) -> tuple[dict[str, Any], Usage]:
    system = SYSTEM_NOTE + (f"\n\n## About the user\n{memory_profile}" if memory_profile else "")
    head = [f"Title: {meta.title}"]
    if meta.authors:
        head.append("Authors: " + ", ".join(meta.authors[:12]))
    if meta.published:
        head.append(f"Published: {meta.published}")
    if meta.abstract:
        head.append(f"Abstract: {meta.abstract}")
    user = "\n".join(head) + "\n\n--- TEXT ---\n" + text
    resp = provider.complete(system=system, messages=[Message(role="user", content=user)], json_schema=NOTE_SCHEMA, effort=effort)
    data = extract_json(resp.text)
    if not isinstance(data, dict) or not any(k in data for k in SECTIONS):
        return _fallback_fields(resp.text), resp.usage
    out: dict[str, Any] = {}
    for key in ("one_line", *SECTIONS, "confidence"):
        v = data.get(key, "")
        out[key] = str(v).strip() if not isinstance(v, (list, dict)) else json.dumps(v, ensure_ascii=False)
    for key in ("key_terms", "tags"):
        v = data.get(key) or []
        if isinstance(v, str):
            v = [x.strip() for x in v.split(",") if x.strip()]
        out[key] = [str(x).strip() for x in v if str(x).strip()][:10]
    out["tags"] = [re.sub(r"[^a-z0-9-]+", "-", t.lower()).strip("-") for t in out["tags"]]
    out["tags"] = [t for t in out["tags"] if t][:6]
    return out, resp.usage


# --------------------------------------------------------------------------- render


def render_note(meta: PaperMeta, fields: dict[str, Any], *, model: str, extra_tags: list[str] | None = None, trimmed: bool = False, warnings: list[str] | None = None) -> str:
    tags = list(dict.fromkeys([*(extra_tags or []), *fields.get("tags", [])]))
    created = datetime.now(UTC).date().isoformat()
    front = frontmatter(
        {
            "title": meta.title,
            "type": "paper",
            "date": created,
            "published": meta.published,
            "authors": meta.authors[:12],
            "source": meta.url,
            "arxiv": meta.arxiv_id,
            "doi": meta.doi,
            "tags": tags,
            "model": model,
        }
    )
    by = ", ".join(meta.authors[:6]) + (" et al." if len(meta.authors) > 6 else "")
    line = " · ".join(x for x in (by, meta.published, f"[source]({meta.url})" if meta.url else "") if x)
    parts = [front, f"# {meta.title}", "", f"_{line}_" if line else "", "", f"**One line:** {fields.get('one_line', '').strip()}", ""]
    headings = {
        "problem": "Problem",
        "method": "Method",
        "data": "Data",
        "results": "Results",
        "limitations": "Limitations",
        "relevance": "Relevance to my work",
    }
    for key, title in headings.items():
        parts += [f"## {title}", "", (fields.get(key) or "Not stated.").strip(), ""]
    if fields.get("key_terms"):
        parts += ["## Key terms", "", ", ".join(fields["key_terms"]), ""]
    gaps = (fields.get("confidence") or "").strip()
    notes = list(warnings or [])
    if trimmed:
        notes.append("The text was trimmed to fit the model's context: the beginning and the end were kept.")
    if notes:
        gaps = (gaps + "\n\n" if gaps else "") + "\n".join(f"- {n}" for n in notes)
    parts += ["## Confidence and gaps", "", gaps or "None noted.", ""]
    return "\n".join(parts)


# -------------------------------------------------------------------------------- run


def make_paper_note(
    source: str,
    root: Path,
    provider: Provider,
    *,
    memory_profile: str = "",
    tags: list[str] | None = None,
    cache: SeenStore | None = None,
    client: httpx.Client | None = None,
    index: bool = True,
    out: Path | None = None,
    effort: str | None = None,
    max_chars: int | None = None,
    on_progress=None,
) -> PaperNoteResult:
    progress = on_progress or (lambda stage, msg: None)
    started = time.monotonic()
    ref = resolve_source(source)
    progress("fetch", f"{ref.kind}: {ref.arxiv_id or ref.url or ref.path}")
    meta, text, warnings = load_source(ref, cache=cache, client=client)
    budget = max_chars or text_budget(provider)
    body, trimmed = trim_text(text, budget)
    progress("fetch", f"{meta.title[:80]} · {len(text):,} chars" + (f" (trimmed to {budget:,})" if trimmed else ""))
    progress("note", f"writing the note with {provider.model}")
    fields, usage = write_note_fields(body, meta, provider, memory_profile=memory_profile, effort=effort)
    md = render_note(meta, fields, model=provider.model, extra_tags=tags, trimmed=trimmed, warnings=warnings)
    path = out or unique_path(notes_dir(root) / "papers", dated_stem(meta.title))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(md, encoding="utf-8")
    progress("write", str(path))
    indexed = None
    if index:
        progress("index", "embedding the note for doc-qa")
        results = index_paths(root, [path])
        indexed = results[0] if results else None
        if indexed and indexed.status == "error":
            warnings.append(f"not indexed: {indexed.error}")
    return PaperNoteResult(
        path=path,
        meta=meta,
        fields=fields,
        usage=usage,
        seconds=round(time.monotonic() - started, 1),
        indexed=indexed,
        warnings=warnings,
        text_chars=len(text),
        trimmed=trimmed,
    )
