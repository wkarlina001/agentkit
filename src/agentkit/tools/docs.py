"""Document tools for agents: search the index, list documents, read pages."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field

from ..harness.registry import tool
from ..rag.answer import format_passages
from ..rag.service import get_rag_service


@tool(read_only=True, untrusted=True)
def query_docs(
    query: Annotated[str, Field(description="What to look for, phrased as a question or key phrase")],
    k: Annotated[int, Field(description="Number of passages to return", ge=1, le=12)] = 6,
    doc: Annotated[str | None, Field(description="Restrict to documents whose title or filename contains this")] = None,
) -> str:
    """Search the indexed documents and return the most relevant passages, numbered for citation."""
    svc = get_rag_service()
    doc_ids = svc.resolve_doc_ids(doc)
    hits = svc.retriever.search(query, k=k, doc_ids=doc_ids)
    if not hits:
        return "No passages found. Is anything ingested? Use list_docs."
    passages, _ = format_passages(hits)
    return passages


@tool(read_only=True)
def list_docs() -> str:
    """List the indexed documents with their page counts."""
    docs = get_rag_service().store.list_docs()
    if not docs:
        return "No documents indexed. Run: agentkit ingest <folder>"
    return "\n".join(f"- {d['title']} ({Path(d['source']).name}, {d['n_pages']} pages)" for d in docs)


@tool(read_only=True, untrusted=True)
def read_pages(
    doc: Annotated[str, Field(description="Part of the document title or filename")],
    start: Annotated[int, Field(description="First page to read (1-based)", ge=1)],
    end: Annotated[int | None, Field(description="Last page to read; defaults to start")] = None,
) -> str:
    """Read specific pages of one indexed document (at most 6 pages per call)."""
    svc = get_rag_service()
    doc_ids = svc.resolve_doc_ids(doc) or []
    if len(doc_ids) > 1:
        names = ", ".join(Path(d["source"]).name for d in svc.store.find_docs(doc))
        return f"'{doc}' matches several documents: {names}. Be more specific."
    last = end if end is not None else start
    last = min(last, start + 5)
    pages = svc.store.get_pages(doc_ids[0], start, last)
    if not pages:
        return f"No pages {start}-{last} in that document."
    return "\n\n".join(f"--- page {p['page']} ---\n{p['text']}" for p in pages)
