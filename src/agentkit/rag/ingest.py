"""Ingest files or folders: parse, chunk, embed, store. Unchanged files are skipped."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .chunk import chunk_document
from .embed import Embedder
from .parse import file_sha256, is_supported, parse_file
from .store import Store


@dataclass
class IngestResult:
    path: str
    status: str  # added | updated | unchanged | skipped | error
    n_pages: int = 0
    n_chunks: int = 0
    error: str = ""


def iter_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files.extend(f for f in sorted(p.rglob("*")) if f.is_file() and is_supported(f) and not f.name.startswith("."))
        elif p.is_file():
            files.append(p)
    return files


def ingest_paths(
    paths: list[Path],
    store: Store,
    embedder: Embedder,
    *,
    chunk_chars: int = 1800,
    overlap_paragraphs: int = 1,
    force: bool = False,
    on_progress: Callable[[IngestResult], None] | None = None,
) -> list[IngestResult]:
    results: list[IngestResult] = []
    touched = False
    for path in iter_files(paths):
        res = _ingest_one(path, store, embedder, chunk_chars, overlap_paragraphs, force)
        results.append(res)
        touched = touched or res.status in ("added", "updated")
        if on_progress:
            on_progress(res)
    if touched:
        store.refresh_fts()
    return results


def _ingest_one(path: Path, store: Store, embedder: Embedder, chunk_chars: int, overlap: int, force: bool) -> IngestResult:
    if not is_supported(path):
        return IngestResult(str(path), "skipped", error="unsupported type")
    try:
        sha = file_sha256(path)
        doc_id = sha[:16]
        existed = store.get_doc(doc_id) is not None
        if not force and store.is_current(doc_id, sha):
            doc = store.get_doc(doc_id) or {}
            return IngestResult(str(path), "unchanged", n_pages=int(doc.get("n_pages", 0)), n_chunks=int(doc.get("n_chunks", 0)))
        parsed = parse_file(path)
        chunks = chunk_document(parsed, target_chars=chunk_chars, overlap_paragraphs=overlap)
        if not chunks:
            return IngestResult(str(path), "skipped", n_pages=len(parsed.pages), error="no text extracted")
        vectors = embedder.embed([c.embedding_text() for c in chunks])
        store.upsert_document(parsed, chunks, vectors)
        return IngestResult(str(path), "updated" if existed else "added", n_pages=len(parsed.pages), n_chunks=len(chunks))
    except Exception as e:  # noqa: BLE001 - keep going with the other files
        return IngestResult(str(path), "error", error=f"{type(e).__name__}: {e}")
