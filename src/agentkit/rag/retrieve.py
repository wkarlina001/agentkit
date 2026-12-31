"""Hybrid retrieval: vector + full-text, reciprocal rank fusion, optional rerank."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .embed import Embedder
from .rerank import Reranker
from .store import Store


@dataclass
class Hit:
    chunk: dict[str, Any]
    score: float
    vec_rank: int | None = None
    fts_rank: int | None = None
    rerank_score: float | None = None

    @property
    def id(self) -> str:
        return self.chunk["id"]


def rrf_fuse(ranked_lists: list[list[dict[str, Any]]], *, k: int = 60) -> list[Hit]:
    """Reciprocal rank fusion over result lists that share an 'id' key."""
    hits: dict[str, Hit] = {}
    for list_index, rows in enumerate(ranked_lists):
        for rank, row in enumerate(rows, start=1):
            hit = hits.get(row["id"])
            if hit is None:
                hit = hits[row["id"]] = Hit(chunk=row, score=0.0)
            hit.score += 1.0 / (k + rank)
            if list_index == 0:
                hit.vec_rank = rank
            elif list_index == 1:
                hit.fts_rank = rank
    return sorted(hits.values(), key=lambda h: h.score, reverse=True)


class Retriever:
    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        reranker: Reranker | None = None,
        *,
        candidates: int = 24,
        rrf_k: int = 60,
    ):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 6, doc_ids: list[str] | None = None) -> list[Hit]:
        qvec = self.embedder.embed([query])[0]
        vec_rows = self.store.vector_search(qvec, self.candidates, doc_ids)
        fts_rows = self.store.fts_search(query, self.candidates, doc_ids)
        fused = rrf_fuse([vec_rows, fts_rows], k=self.rrf_k)[: self.candidates]
        if self.reranker is not None and fused:
            scores = self.reranker.scores(query, [h.chunk["text"] for h in fused])
            for hit, s in zip(fused, scores):
                hit.rerank_score = s
            fused.sort(key=lambda h: (h.rerank_score if h.rerank_score is not None else float("-inf")), reverse=True)
        return fused[:k]
