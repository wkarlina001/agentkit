"""SQLite store: items already shown in a digest, and a cache of fetched pages."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .items import Item

_SCHEMA = """
CREATE TABLE IF NOT EXISTS seen (
    key TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    source TEXT NOT NULL,
    topic TEXT NOT NULL DEFAULT '',
    score INTEGER,
    first_seen TEXT NOT NULL,
    digest TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS page_cache (
    url TEXT PRIMARY KEY,
    fetched_at TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL
);
"""

# Columns added after the first release; older databases get them on open.
_EXTRA_COLUMNS = {
    "rank": "INTEGER NOT NULL DEFAULT 0",  # position in the digest's kept list, 0 when not listed
    "status": "TEXT NOT NULL DEFAULT ''",  # kept | overflow | dropped | untriaged
    "why": "TEXT NOT NULL DEFAULT ''",
    "summary": "TEXT NOT NULL DEFAULT ''",
    "published": "TEXT NOT NULL DEFAULT ''",
}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class SeenStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        have = {r["name"] for r in self.conn.execute("PRAGMA table_info(seen)")}
        with self.conn:
            for col, decl in _EXTRA_COLUMNS.items():
                if col not in have:
                    self.conn.execute(f"ALTER TABLE seen ADD COLUMN {col} {decl}")

    def close(self) -> None:
        self.conn.close()

    # -- seen items --------------------------------------------------------

    def has(self, key: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM seen WHERE key = ?", (key,)).fetchone()
        return row is not None

    def filter_new(self, items: list[Item]) -> tuple[list[Item], int]:
        """Items whose key is not in the table, and how many were already seen."""
        if not items:
            return [], 0
        keys = [it.key() for it in items]
        seen: set[str] = set()
        for i in range(0, len(keys), 500):
            chunk = keys[i : i + 500]
            marks = ",".join("?" * len(chunk))
            seen.update(r["key"] for r in self.conn.execute(f"SELECT key FROM seen WHERE key IN ({marks})", chunk))
        new = [it for it, k in zip(items, keys) if k not in seen]
        return new, len(items) - len(new)

    def mark(
        self,
        items: list[Item],
        digest: str,
        scores: dict[str, int | None] | None = None,
        details: dict[str, dict[str, Any]] | None = None,
    ) -> int:
        """Record items as shown. `details[key]` may carry score, topic, why, rank and status."""
        now = _now()
        rows = []
        for it in items:
            d = (details or {}).get(it.key(), {})
            score = d.get("score", (scores or {}).get(it.key()))
            rows.append((
                it.key(), it.title, it.url, it.source, d.get("topic") or it.topic, score, now, digest,
                int(d.get("rank") or 0), str(d.get("status") or ""), str(d.get("why") or "")[:300],
                " ".join((it.summary or "").split())[:500], it.published or "",
            ))
        with self.conn:
            self.conn.executemany(
                "INSERT OR IGNORE INTO seen (key, title, url, source, topic, score, first_seen, digest, rank, status, why, summary, published)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                rows,
            )
        return len(rows)

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM seen ORDER BY first_seen DESC, rowid DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def latest_digest(self) -> str | None:
        row = self.conn.execute("SELECT digest FROM seen WHERE digest != '' ORDER BY first_seen DESC, rowid DESC LIMIT 1").fetchone()
        return row["digest"] if row else None

    def digest_items(self, digest: str) -> list[dict[str, Any]]:
        """Every item of one digest: listed items first in digest order, then the rest by score."""
        rows = self.conn.execute(
            "SELECT * FROM seen WHERE digest = ? ORDER BY CASE WHEN rank > 0 THEN 0 ELSE 1 END, rank, score DESC, title",
            (digest,),
        )
        return [dict(r) for r in rows]

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM seen").fetchone()[0])

    def digests(self) -> list[tuple[str, int]]:
        rows = self.conn.execute("SELECT digest, COUNT(*) AS n FROM seen GROUP BY digest ORDER BY digest DESC")
        return [(r["digest"], int(r["n"])) for r in rows]

    def clear(self) -> int:
        with self.conn:
            n = self.count()
            self.conn.execute("DELETE FROM seen")
        return n

    # -- page cache --------------------------------------------------------

    def cache_get(self, url: str, max_age_days: int = 7) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM page_cache WHERE url = ?", (url,)).fetchone()
        if row is None:
            return None
        fetched = datetime.fromisoformat(row["fetched_at"])
        if datetime.now(UTC) - fetched > timedelta(days=max_age_days):
            return None
        return dict(row)

    def cache_put(self, url: str, title: str, text: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO page_cache (url, fetched_at, title, text) VALUES (?,?,?,?)",
                (url, _now(), title, text),
            )

    def cache_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM page_cache").fetchone()[0])


_default: SeenStore | None = None


def default_store(root: Path | None = None) -> SeenStore:
    """Process-wide store at <root>/data/agentkit.sqlite (data_dir from config when present)."""
    global _default
    if _default is None:
        from ..config import load_rag_config, project_root

        root = root or project_root()
        data_dir = load_rag_config(root).data_dir
        _default = SeenStore(root / data_dir / "agentkit.sqlite")
    return _default
