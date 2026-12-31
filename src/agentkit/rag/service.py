"""Wire the document pipeline from config, once per process."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import ConfigError, RagConfig, load_dotenv, load_rag_config, project_root
from .embed import Embedder, make_embedder
from .rerank import Reranker, make_reranker
from .retrieve import Retriever
from .store import Store


@dataclass
class RagService:
    root: Path
    cfg: RagConfig
    store: Store
    embedder: Embedder
    reranker: Reranker | None
    retriever: Retriever

    def resolve_doc_ids(self, doc: str | None) -> list[str] | None:
        """Map a user-supplied name fragment to doc ids; None means all documents."""
        if not doc:
            return None
        matches = self.store.find_docs(doc)
        if not matches:
            known = ", ".join(Path(d["source"]).name for d in self.store.list_docs()) or "none indexed"
            raise ConfigError(f"no indexed document matches '{doc}'. Indexed: {known}")
        return [m["doc_id"] for m in matches]


_services: dict[Path, RagService] = {}


def get_rag_service(root: Path | None = None, *, with_reranker: bool = True) -> RagService:
    root = root or project_root()
    key = root / ("rerank" if with_reranker else "norerank")
    if key in _services:
        return _services[key]
    load_dotenv(root)
    cfg = load_rag_config(root)
    store = Store(root / cfg.data_dir / "lancedb")
    embedder = make_embedder(cfg.embeddings)
    reranker = make_reranker(cfg.reranker) if with_reranker else None
    retriever = Retriever(store, embedder, reranker, candidates=cfg.candidates)
    svc = RagService(root=root, cfg=cfg, store=store, embedder=embedder, reranker=reranker, retriever=retriever)
    _services[key] = svc
    return svc
