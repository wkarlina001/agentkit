"""Scholarly search tools: arXiv, Semantic Scholar, OpenAlex."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from ..harness.registry import tool
from ..watch.config import SourceSpec
from ..watch.sources import fetch_arxiv, fetch_openalex, fetch_semantic_scholar, make_client, since_datetime
from .web import _format


@tool(read_only=True, untrusted=True)
def search_arxiv(
    query: Annotated[str, Field(description='arXiv query, e.g. abs:"air traffic" AND abs:"language model", or plain keywords')],
    max_results: Annotated[int, Field(ge=1, le=25)] = 8,
    days: Annotated[int, Field(description="Only papers submitted within this many days", ge=1, le=3650)] = 365,
) -> str:
    """Search arXiv for recent papers; returns title, date, URL and abstract snippet."""
    q = query if ":" in query else " AND ".join(f"all:{w}" for w in query.replace('"', "").split()[:6])
    spec = SourceSpec(kind="arxiv", name="arXiv", query=q, max=max_results)
    with make_client() as client:
        items = fetch_arxiv(spec, since_datetime(days), client)
    return _format(items, 400) if items else "No arXiv results."


@tool(read_only=True, untrusted=True)
def search_semantic_scholar(
    query: Annotated[str, Field(description="Keyword query")],
    max_results: Annotated[int, Field(ge=1, le=25)] = 8,
    days: Annotated[int, Field(ge=1, le=3650)] = 730,
) -> str:
    """Search Semantic Scholar (needs S2_API_KEY for reliable access); returns papers with abstracts."""
    spec = SourceSpec(kind="semantic_scholar", name="Semantic Scholar", query=query, max=max_results)
    with make_client() as client:
        items = fetch_semantic_scholar(spec, since_datetime(days), client)
    return _format(items, 400) if items else "No Semantic Scholar results."


@tool(read_only=True, untrusted=True)
def search_openalex(
    query: Annotated[str, Field(description="Keyword query")],
    max_results: Annotated[int, Field(ge=1, le=25)] = 8,
    days: Annotated[int, Field(ge=1, le=3650)] = 730,
) -> str:
    """Search OpenAlex for scholarly works; returns title, venue, date, URL and abstract snippet."""
    spec = SourceSpec(kind="openalex", name="OpenAlex", query=query, max=max_results)
    with make_client() as client:
        items = fetch_openalex(spec, since_datetime(days), client)
    return _format(items, 400) if items else "No OpenAlex results."
