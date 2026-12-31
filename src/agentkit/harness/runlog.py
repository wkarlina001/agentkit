"""Append-only JSONL run logs under <root>/runs/YYYY-MM-DD/."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class RunLog:
    def __init__(self, root: Path, agent: str, profile: str):
        day = datetime.now().strftime("%Y-%m-%d")
        self.run_id = f"{datetime.now().strftime('%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.path = root / "runs" / day / f"{agent}-{self.run_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._start = time.monotonic()
        self.write("start", agent=agent, profile=profile)

    def write(self, kind: str, **payload: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "t": round(time.monotonic() - self._start, 3),
            "kind": kind,
            **payload,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def list_runs(root: Path, limit: int = 20) -> list[Path]:
    runs_dir = root / "runs"
    if not runs_dir.exists():
        return []
    files = sorted(runs_dir.glob("*/*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[:limit]


def read_run(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records
