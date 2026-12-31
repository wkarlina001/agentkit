"""Paragraph-aware chunking with page spans and light overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .parse import ParsedDoc


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    source: str
    index: int
    page_start: int
    page_end: int
    section: str
    text: str

    def embedding_text(self) -> str:
        """Text sent to the embedder: a small context prefix helps retrieval."""
        return f"{self.doc_title} (p.{self.page_start})\n{self.text}"


def chunk_document(
    doc: ParsedDoc,
    *,
    target_chars: int = 1800,
    max_chars: int = 2400,
    overlap_paragraphs: int = 1,
) -> list[Chunk]:
    units: list[tuple[int, str]] = []  # (page number, paragraph)
    for page in doc.pages:
        for para in re.split(r"\n\s*\n", page.text):
            para = para.strip()
            if not para:
                continue
            for piece in _split_long(para, max_chars):
                units.append((page.number, piece))

    chunks: list[Chunk] = []
    buf: list[int] = []  # indices into units
    emitted_upto = -1  # highest unit index already included in an emitted chunk

    def flush() -> None:
        nonlocal buf, emitted_upto
        if not buf or buf[-1] <= emitted_upto:
            return
        selected = [units[i] for i in buf]
        chunks.append(
            Chunk(
                id=f"{doc.doc_id}:{len(chunks):04d}",
                doc_id=doc.doc_id,
                doc_title=doc.title,
                source=doc.source,
                index=len(chunks),
                page_start=selected[0][0],
                page_end=selected[-1][0],
                section="",
                text="\n\n".join(u[1] for u in selected),
            )
        )
        emitted_upto = buf[-1]
        buf = buf[-overlap_paragraphs:] if overlap_paragraphs > 0 else []

    size = 0
    for idx, (_, text) in enumerate(units):
        if buf and size + len(text) > target_chars:
            flush()
            size = sum(len(units[i][1]) for i in buf)
            if buf and size + len(text) > target_chars:
                buf, size = [], 0  # overlap would not leave room: drop it
        buf.append(idx)
        size += len(text)
    flush()
    return chunks


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces: list[str] = []
    buf = ""
    for s in sentences:
        if buf and len(buf) + 1 + len(s) > max_chars:
            pieces.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
        while len(buf) > max_chars:  # a single run-on sentence
            pieces.append(buf[:max_chars])
            buf = buf[max_chars:]
    if buf:
        pieces.append(buf)
    return pieces
