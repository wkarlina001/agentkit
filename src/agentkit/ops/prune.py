"""Retention: delete run logs, per-run eval reports and unrated episodes older than N days."""

from __future__ import annotations

import shutil
from datetime import date, datetime, timedelta
from pathlib import Path


def cutoff(days: int, today: date | None = None) -> date:
    return (today or date.today()) - timedelta(days=days)


def prune_runs(root: Path, days: int, *, dry_run: bool = False, today: date | None = None) -> list[Path]:
    """Remove runs/YYYY-MM-DD folders older than `days`; returns the folders affected."""
    runs_dir = root / "runs"
    if not runs_dir.exists():
        return []
    limit = cutoff(days, today)
    gone: list[Path] = []
    for folder in sorted(runs_dir.iterdir()):
        if not folder.is_dir():
            continue
        try:
            day = date.fromisoformat(folder.name)
        except ValueError:
            continue
        if day < limit:
            gone.append(folder)
            if not dry_run:
                shutil.rmtree(folder)
    return gone


def prune_reports(root: Path, days: int, *, dry_run: bool = False, today: date | None = None) -> list[Path]:
    """Remove per-run eval reports (JSON) older than `days`. Matrix tables (*-matrix.md) are kept: they are documentation."""
    reports = root / "evals" / "reports"
    if not reports.exists():
        return []
    limit = cutoff(days, today)
    gone: list[Path] = []
    for path in sorted(reports.glob("*.json")):
        try:
            day = datetime.strptime(path.name[:8], "%Y%m%d").date()
        except ValueError:
            continue
        if day < limit:
            gone.append(path)
            if not dry_run:
                path.unlink()
    return gone
