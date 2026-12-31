"""LanceDB-backed store: three tables (docs, pages, chunks) in one directory."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lancedb

from .chunk import Chunk
from .parse import ParsedDoc

_DOCS, _PAGES, _CHUNKS = "docs", "pages", "chunks"
_FTS_SAFE = re.compile(r"[^\w\s-]", re.UNICODE)


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(self.path))

    # ------------------------------------------------------------- internals

    def _table(self, name: str) -> Any | None:
        if name in self.db.table_names():
            return self.db.open_table(name)
        return None

    def _add(self, name: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        tbl = self._table(name)
        if tbl is None:
            self.db.create_table(name, data=rows)
        else:
            tbl.add(rows)

    def _scan(self, name: str, predicate=None) -> list[dict[str, Any]]:
        tbl = self._table(name)
        if tbl is None:
            return []
        rows = tbl.to_arrow().to_pylist()
        return [r for r in rows if predicate is None or predicate(r)]

    @staticmethod
    def _where_docs(doc_ids: list[str] | None) -> str | None:
        if not doc_ids:
            return None
        safe = [d for d in doc_ids if re.fullmatch(r"[0-9a-f]{16}", d)]
        if not safe:
            return "doc_id = '__none__'"
        return "doc_id IN (" + ", ".join(f"'{d}'" for d in safe) + ")"

    # ------------------------------------------------------------- documents

    def get_doc(self, doc_id: str) -> dict[str, Any] | None:
        rows = self._scan(_DOCS, lambda r: r["doc_id"] == doc_id)
        return rows[0] if rows else None

    def list_docs(self) -> list[dict[str, Any]]:
        return sorted(self._scan(_DOCS), key=lambda r: r.get("title", ""))

    def find_docs(self, needle: str) -> list[dict[str, Any]]:
        n = needle.lower()
        return [
            r
            for r in self.list_docs()
            if n in r["title"].lower() or n in Path(r["source"]).name.lower() or r["doc_id"].startswith(n)
        ]

    def is_current(self, doc_id: str, sha256: str) -> bool:
        doc = self.get_doc(doc_id)
        return bool(doc and doc.get("sha256") == sha256)

    def delete_document(self, doc_id: str) -> None:
        for name in (_DOCS, _PAGES, _CHUNKS):
            tbl = self._table(name)
            if tbl is not None:
                tbl.delete(f"doc_id = '{doc_id}'")

    def upsert_document(self, doc: ParsedDoc, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        self.delete_document(doc.doc_id)
        self._add(
            _DOCS,
            [
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "source": doc.source,
                    "sha256": doc.sha256,
                    "kind": doc.kind,
                    "n_pages": len(doc.pages),
                    "n_chunks": len(chunks),
                    "n_chars": doc.n_chars,
                    "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
            ],
        )
        self._add(_PAGES, [{"doc_id": doc.doc_id, "page": p.number, "text": p.text} for p in doc.pages])
        self._add(
            _CHUNKS,
            [
                {
                    "id": c.id,
                    "doc_id": c.doc_id,
                    "doc_title": c.doc_title,
                    "source": c.source,
                    "index": c.index,
                    "page_start": c.page_start,
                    "page_end": c.page_end,
                    "section": c.section,
                    "text": c.text,
                    "vector": v,
                }
                for c, v in zip(chunks, vectors)
            ],
        )

    def refresh_fts(self) -> None:
        tbl = self._table(_CHUNKS)
        if tbl is not None and tbl.count_rows() > 0:
            tbl.create_fts_index("text", use_tantivy=False, replace=True)

    # ----------------------------------------------------------------- pages

    def get_pages(self, doc_id: str, start: int | None = None, end: int | None = None) -> list[dict[str, Any]]:
        rows = self._scan(
            _PAGES,
            lambda r: r["doc_id"] == doc_id
            and (start is None or r["page"] >= start)
            and (end is None or r["page"] <= end),
        )
        return sorted(rows, key=lambda r: r["page"])

    # ---------------------------------------------------------------- search

    def vector_search(self, vector: list[float], k: int, doc_ids: list[str] | None = None) -> list[dict[str, Any]]:
        tbl = self._table(_CHUNKS)
        if tbl is None:
            return []
        q = tbl.search(vector).limit(k)
        where = self._where_docs(doc_ids)
        if where:
            q = q.where(where, prefilter=True)
        return [_strip(r) for r in q.to_list()]

    def fts_search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[dict[str, Any]]:
        tbl = self._table(_CHUNKS)
        if tbl is None:
            return []
        clean = _FTS_SAFE.sub(" ", query).strip()
        if not clean:
            return []
        q = tbl.search(clean, query_type="fts").limit(k)
        where = self._where_docs(doc_ids)
        if where:
            q = q.where(where)
        try:
            rows = q.to_list()
        except Exception:  # noqa: BLE001 - no FTS index yet, or a query the parser rejects
            return []
        return [_strip(r) for r in rows]

    def stats(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for name in (_DOCS, _PAGES, _CHUNKS):
            tbl = self._table(name)
            out[name] = tbl.count_rows() if tbl is not None else 0
        return out


def _strip(row: dict[str, Any]) -> dict[str, Any]:
    row.pop("vector", None)
    return row
