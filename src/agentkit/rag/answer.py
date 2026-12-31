"""Answer a question from retrieved passages or a whole document, with checked citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..llm.base import Message, Provider, Usage
from .retrieve import Hit

_CITE_RE = re.compile(r"\[(\s*\d+(?:\s*[,;]\s*\d+)*\s*)\]")
_PAGE_CITE_RE = re.compile(r"\[\s*p\.?\s*(\d+)\s*\]", re.IGNORECASE)

SYSTEM_RAG = """You answer questions about the user's documents using only the passages provided.
Rules:
- Cite every factual statement with the passage number in square brackets, e.g. [2] or [1][3].
- Only cite passage numbers that exist. Never invent sources or details not in the passages.
- If the passages do not contain the answer, say so plainly and name what is missing.
- Be concise. Keep the passages' own terms, names and numbers."""

SYSTEM_WHOLE = """You answer questions about one document, given in full below with page markers.
Rules:
- Cite the page for every factual statement as [p.N], e.g. [p.3].
- Only cite pages that exist in the document. Never invent details.
- If the document does not contain the answer, say so plainly.
- Be concise. Keep the document's own terms, names and numbers."""


@dataclass
class Source:
    n: int
    doc_title: str
    source: str
    page_start: int
    page_end: int
    chunk_id: str

    def label(self) -> str:
        pages = f"p.{self.page_start}" if self.page_start == self.page_end else f"p.{self.page_start}-{self.page_end}"
        return f"{self.doc_title}, {pages} ({Path(self.source).name})"


@dataclass
class Answer:
    text: str
    mode: str  # "rag" | "whole"
    sources: list[Source]
    cited: list[int]
    dropped_citations: list[int]
    usage: Usage
    hits: list[Hit] = field(default_factory=list)

    def cited_sources(self) -> list[Source]:
        by_n = {s.n: s for s in self.sources}
        return [by_n[n] for n in self.cited if n in by_n]


# -------------------------------------------------------------------- passages


def format_passages(hits: list[Hit]) -> tuple[str, list[Source]]:
    blocks: list[str] = []
    sources: list[Source] = []
    for n, hit in enumerate(hits, start=1):
        c = hit.chunk
        src = Source(
            n=n,
            doc_title=c["doc_title"],
            source=c["source"],
            page_start=int(c["page_start"]),
            page_end=int(c["page_end"]),
            chunk_id=c["id"],
        )
        sources.append(src)
        blocks.append(f"[{n}] {src.label()}\n{c['text']}")
    return "\n\n".join(blocks), sources


def check_citations(text: str, valid: set[int]) -> tuple[str, list[int], list[int]]:
    """Drop citations to numbers outside `valid`. Returns (text, cited in order, dropped)."""
    cited: list[int] = []
    dropped: list[int] = []

    def repl(match: re.Match[str]) -> str:
        nums = [int(x) for x in re.findall(r"\d+", match.group(1))]
        keep = []
        for n in nums:
            if n in valid:
                keep.append(n)
                if n not in cited:
                    cited.append(n)
            else:
                dropped.append(n)
        return "".join(f"[{n}]" for n in keep)

    cleaned = _CITE_RE.sub(repl, text)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    return cleaned.strip(), cited, dropped


def check_page_citations(text: str, valid_pages: set[int]) -> tuple[str, list[int], list[int]]:
    cited: list[int] = []
    dropped: list[int] = []

    def repl(match: re.Match[str]) -> str:
        n = int(match.group(1))
        if n in valid_pages:
            if n not in cited:
                cited.append(n)
            return f"[p.{n}]"
        dropped.append(n)
        return ""

    cleaned = _PAGE_CITE_RE.sub(repl, text)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    return cleaned.strip(), cited, dropped


# --------------------------------------------------------------------- answers


def answer_with_passages(question: str, hits: list[Hit], provider: Provider, *, extra_context: str = "") -> Answer:
    passages, sources = format_passages(hits)
    if not hits:
        return Answer(
            text="No passages were retrieved, so I cannot answer from the documents.",
            mode="rag",
            sources=[],
            cited=[],
            dropped_citations=[],
            usage=Usage(),
        )
    system = SYSTEM_RAG + (f"\n\n## Background on the user\n{extra_context}" if extra_context else "")
    user = f"Passages:\n\n{passages}\n\nQuestion: {question}"
    resp = provider.complete(system=system, messages=[Message(role="user", content=user)])
    text, cited, dropped = check_citations(resp.text, {s.n for s in sources})
    return Answer(text=text, mode="rag", sources=sources, cited=cited, dropped_citations=dropped, usage=resp.usage, hits=hits)


def answer_whole_document(
    question: str,
    doc: dict[str, Any],
    pages: list[dict[str, Any]],
    provider: Provider,
    *,
    extra_context: str = "",
) -> Answer:
    body = "\n\n".join(f"--- page {p['page']} ---\n{p['text']}" for p in pages)
    system = SYSTEM_WHOLE + (f"\n\n## Background on the user\n{extra_context}" if extra_context else "")
    user = f"Document: {doc['title']} ({Path(doc['source']).name})\n\n{body}\n\nQuestion: {question}"
    resp = provider.complete(system=system, messages=[Message(role="user", content=user)])
    valid = {int(p["page"]) for p in pages}
    text, cited_pages, dropped = check_page_citations(resp.text, valid)
    sources = [
        Source(n=p, doc_title=doc["title"], source=doc["source"], page_start=p, page_end=p, chunk_id=f"{doc['doc_id']}:p{p}")
        for p in cited_pages
    ]
    return Answer(text=text, mode="whole", sources=sources, cited=cited_pages, dropped_citations=dropped, usage=resp.usage)


def estimate_tokens(n_chars: int) -> int:
    return n_chars // 4 + 1


def fits_context(n_chars: int, context_window: int, fraction: float = 0.6, reserve_tokens: int = 3000) -> bool:
    return estimate_tokens(n_chars) + reserve_tokens <= int(context_window * fraction)
