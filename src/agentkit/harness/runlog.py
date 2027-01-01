"""Append-only JSONL run logs under <root>/runs/YYYY-MM-DD/.

The `start` record carries a fingerprint (agent file, skills, memory profile, model and its
build digest) so any result can be traced to what produced it. With `ops.redact_logs: true`
in config/models.yaml, emails, credentials and home paths are masked as records are written.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class RunLog:
    def __init__(self, root: Path, agent: str, profile: str, *, fingerprint: dict[str, Any] | None = None, redact: bool | None = None):
        day = datetime.now().strftime("%Y-%m-%d")
        self.run_id = f"{datetime.now().strftime('%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.path = root / "runs" / day / f"{agent}-{self.run_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._start = time.monotonic()
        if redact is None:
            try:
                from ..config import load_ops_config

                redact = load_ops_config(root).redact_logs
            except Exception:  # noqa: BLE001 - no config: no redaction
                redact = False
        self.redact = bool(redact)
        if fingerprint is None:
            try:
                from ..ops.fingerprint import fingerprint_for

                fingerprint = fingerprint_for(root, agent, profile)
            except Exception:  # noqa: BLE001 - a fingerprint must never fail a run
                fingerprint = None
        self.fingerprint = fingerprint
        self.write("start", agent=agent, profile=profile, fingerprint=fingerprint)

    def write(self, kind: str, **payload: Any) -> None:
        if self.redact:
            from ..ops.redact import redact_obj

            payload = redact_obj(payload)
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
