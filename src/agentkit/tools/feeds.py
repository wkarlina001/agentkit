"""Feed and community tools: RSS, Hacker News, GitHub."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from ..harness.registry import tool
from ..watch.config import SourceSpec
from ..watch.sources import fetch_github, fetch_hn, fetch_rss, make_client, since_datetime
from .web import _format


@tool(read_only=True, untrusted=True)
def read_rss(
    url: Annotated[str, Field(description="RSS or Atom feed URL")],
    max_items: Annotated[int, Field(ge=1, le=30)] = 10,
    days: Annotated[int, Field(description="Only entries newer than this many days", ge=1, le=3650)] = 30,
) -> str:
    """Read an RSS/Atom feed and return its newest entries."""
    spec = SourceSpec(kind="rss", url=url, max=max_items)
    with make_client() as client:
        items = fetch_rss(spec, since_datetime(days), client)
    return _format(items) if items else "No entries in that window."


@tool(read_only=True, untrusted=True)
def search_hn(
    query: Annotated[str, Field(description="Keywords")],
    days: Annotated[int, Field(ge=1, le=3650)] = 30,
    max_results: Annotated[int, Field(ge=1, le=30)] = 10,
    min_points: Annotated[int, Field(description="Minimum upvotes", ge=0)] = 10,
) -> str:
    """Search Hacker News stories by keyword and recency."""
    spec = SourceSpec(kind="hn", name="Hacker News", query=query, max=max_results, extra={"min_points": min_points})
    with make_client() as client:
        items = fetch_hn(spec, since_datetime(days), client)
    return _format(items) if items else "No Hacker News stories matched."


@tool(read_only=True, untrusted=True)
def search_github(
    query: Annotated[str, Field(description="Repository search keywords")],
    days: Annotated[int, Field(description="Repositories created within this many days", ge=1, le=3650)] = 90,
    max_results: Annotated[int, Field(ge=1, le=30)] = 10,
    min_stars: Annotated[int, Field(ge=0)] = 0,
) -> str:
    """Search GitHub for recently created repositories (set GITHUB_TOKEN for a higher rate limit)."""
    spec = SourceSpec(kind="github", name="GitHub", query=query, max=max_results, extra={"min_stars": min_stars})
    with make_client() as client:
        items = fetch_github(spec, since_datetime(days), client)
    return _format(items) if items else "No repositories matched."
