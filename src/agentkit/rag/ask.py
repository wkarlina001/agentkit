"""Answer a question from the indexed documents: whole document when one is named and fits,
retrieval with checked citations otherwise. Shared by the CLI, the MCP server and the API."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..config import ConfigError
from ..llm.base import Provider
from .answer import Answer, answer_whole_document, answer_with_passages, fits_context
from .service import RagService


def ask_documents(
    question: str,
    svc: RagService,
    provider: Provider,
    *,
    context_window: int,
    doc: str | None = None,
    k: int | None = None,
    whole: bool | None = None,
    extra_context: str = "",
    on_retrieval: Callable[[list[dict[str, Any]]], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
) -> Answer:
    doc_ids = svc.resolve_doc_ids(doc)
    use_whole = False
    target: dict[str, Any] = {}
    if doc_ids and len(doc_ids) == 1:
        target = svc.store.get_doc(doc_ids[0]) or {}
        fits = fits_context(int(target.get("n_chars", 0)), context_window, svc.cfg.whole_doc_fraction)
        use_whole = whole is True or (whole is None and fits)
        if whole is True and not fits and on_warning:
            on_warning("the document probably exceeds the model's context; trying anyway")
    elif whole is True:
        raise ConfigError("whole-document mode needs a document filter matching exactly one document")

    if use_whole:
        pages = svc.store.get_pages(target["doc_id"])
        return answer_whole_document(question, target, pages, provider, extra_context=extra_context)
    hits = svc.retriever.search(question, k=k or svc.cfg.top_k, doc_ids=doc_ids)
    if on_retrieval:
        on_retrieval([{"id": h.id, "page": h.chunk["page_start"], "rerank": h.rerank_score, "rrf": round(h.score, 5)} for h in hits])
    return answer_with_passages(question, hits, provider, extra_context=extra_context)


def render_answer(ans: Answer) -> str:
    """The answer text followed by its Sources list, as plain Markdown."""
    cited = ans.cited_sources()
    if not cited:
        return ans.text
    tag = "[{n}]" if ans.mode == "rag" else "[p.{n}]"
    lines = [ans.text, "", "Sources"]
    lines += [f"  {tag.format(n=s.n)} {s.label()}" for s in cited]
    return "\n".join(lines)
