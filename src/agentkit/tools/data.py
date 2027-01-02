"""Dataset tools for agents: the deterministic first-look profile as a tool."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from ..harness.registry import tool
from ..sandbox import clip
from .files import policy


@tool(read_only=True, untrusted=True)
def profile_dataset(
    path: Annotated[str, Field(description="CSV, TSV, parquet, feather, JSON lines or Excel file")],
    target: Annotated[str | None, Field(description="Target column, if known; otherwise it is inferred from the name")] = None,
    max_rows: Annotated[int, Field(description="Rows to profile (the first N)", ge=100, le=2_000_000)] = 100_000,
) -> str:
    """Profile a dataset: schema, missing values, distributions, likely target, leakage suspects and correlated columns, as Markdown."""
    from ..tasks.firstlook import profile_dataset as _profile
    from ..tasks.firstlook import render_report

    p = policy().resolve(path)
    if not p.exists():
        return f"No such file: {p}"
    prof = _profile(p, target=target, max_rows=max_rows)
    report = render_report(prof, repro=False)
    return clip(report, 14_000)
