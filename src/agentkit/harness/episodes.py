"""Episodic memory: what each agent did on earlier requests, recalled before a new one.

An episode is one finished run: the request, the tools called with their key arguments, and the
answer. Before a run, the few most similar episodes of the same agent are put in the system
prompt as worked examples, so the agent repeats what worked instead of rediscovering it. Ratings
(agentkit episodes rate, chat /good and /bad) promote or exclude episodes.

Storage: SQLite with FTS5 at <data_dir>/episodes.sqlite, optional embedding vectors when
`episodes.embed` is on in models.yaml (off by default: on a one-model laptop, embedding every
request would swap the chat model out of memory).
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import uuid
from array import array
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..llm.base import ToolCall

_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY,
    agent TEXT NOT NULL,
    profile TEXT NOT NULL DEFAULT '',
    ts TEXT NOT NULL,
    request TEXT NOT NULL,
    answer TEXT NOT NULL DEFAULT '',
    tools TEXT NOT NULL DEFAULT '[]',
    steps INTEGER NOT NULL DEFAULT 0,
    stop_reason TEXT NOT NULL DEFAULT '',
    tool_errors INTEGER NOT NULL DEFAULT 0,
    rating INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT '',
    run_path TEXT NOT NULL DEFAULT '',
    vector BLOB
);
CREATE INDEX IF NOT EXISTS episodes_agent ON episodes(agent, ts);
"""
_FTS = "CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(id UNINDEXED, request, answer)"


@dataclass
class Episode:
    agent: str
    request: str
    answer: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)  # [{"name": ..., "args": {...}}]
    steps: int = 0
    stop_reason: str = "end_turn"
    tool_errors: int = 0
    profile: str = ""
    ts: str = ""
    rating: int = 0  # 1 good, -1 bad, 0 unrated
    note: str = ""
    run_path: str = ""
    id: str = ""
    score: float = 0.0  # recall score, not stored

    def __post_init__(self) -> None:
        self.id = self.id or uuid.uuid4().hex[:12]
        self.ts = self.ts or datetime.now(UTC).isoformat(timespec="seconds")

    def tool_names(self) -> list[str]:
        return [t["name"] for t in self.tools]


class EpisodeStore:
    def __init__(self, path: Path, embedder: Any | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.fts = True
        try:
            self.conn.execute(_FTS)
        except sqlite3.OperationalError:  # SQLite built without FTS5
            self.fts = False
        self.embedder = embedder

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------ write

    def add(self, ep: Episode, *, embed: bool = True) -> Episode:
        vector = None
        if embed and self.embedder is not None:
            try:
                vector = array("f", self.embedder.embed([ep.request])[0]).tobytes()
            except Exception:  # noqa: BLE001 - recall falls back to text search
                vector = None
        with self.conn:
            # The same request to the same agent (eval reruns, repeated chores) keeps one unrated copy.
            if ep.rating == 0:
                dupes = [r["id"] for r in self.conn.execute(
                    "SELECT id FROM episodes WHERE agent = ? AND request = ? AND rating = 0 AND id != ?", (ep.agent, ep.request, ep.id))]
                for d in dupes:
                    self.conn.execute("DELETE FROM episodes WHERE id = ?", (d,))
                    if self.fts:
                        self.conn.execute("DELETE FROM episodes_fts WHERE id = ?", (d,))
            self.conn.execute(
                "INSERT OR REPLACE INTO episodes (id, agent, profile, ts, request, answer, tools, steps, stop_reason, tool_errors, rating, note, run_path, vector)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ep.id, ep.agent, ep.profile, ep.ts, ep.request, ep.answer, json.dumps(ep.tools, ensure_ascii=False), ep.steps,
                 ep.stop_reason, ep.tool_errors, ep.rating, ep.note, ep.run_path, vector),
            )
            if self.fts:
                self.conn.execute("DELETE FROM episodes_fts WHERE id = ?", (ep.id,))
                self.conn.execute("INSERT INTO episodes_fts (id, request, answer) VALUES (?,?,?)", (ep.id, ep.request, ep.answer))
        return ep

    def rate(self, id_prefix: str, rating: int, note: str = "") -> Episode | None:
        row = self.conn.execute("SELECT * FROM episodes WHERE id LIKE ? ORDER BY ts DESC LIMIT 2", (id_prefix + "%",)).fetchall()
        if len(row) != 1 and not (row and row[0]["id"] == id_prefix):
            return None
        ep = _row_to_episode(row[0])
        with self.conn:
            self.conn.execute("UPDATE episodes SET rating = ?, note = ? WHERE id = ?", (rating, note or ep.note, ep.id))
        ep.rating, ep.note = rating, note or ep.note
        return ep

    def by_run(self, run_path: str) -> Episode | None:
        row = self.conn.execute("SELECT * FROM episodes WHERE run_path = ?", (run_path,)).fetchone()
        return _row_to_episode(row) if row else None

    def clear(self, agent: str | None = None) -> int:
        with self.conn:
            if agent:
                ids = [r["id"] for r in self.conn.execute("SELECT id FROM episodes WHERE agent = ?", (agent,))]
                self.conn.execute("DELETE FROM episodes WHERE agent = ?", (agent,))
            else:
                ids = [r["id"] for r in self.conn.execute("SELECT id FROM episodes")]
                self.conn.execute("DELETE FROM episodes")
            if self.fts and ids:
                self.conn.executemany("DELETE FROM episodes_fts WHERE id = ?", [(i,) for i in ids])
        return len(ids)

    # ------------------------------------------------------------------- read

    def prune(self, days: int, *, keep_rated: bool = True) -> int:
        """Delete episodes older than `days`; rated ones are kept unless keep_rated is False. Returns the count removed."""
        from datetime import timedelta

        limit = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")
        where = "ts < ?" + (" AND rating = 0" if keep_rated else "")
        ids = [r[0] for r in self.conn.execute(f"SELECT id FROM episodes WHERE {where}", (limit,)).fetchall()]
        for i in ids:
            self.conn.execute("DELETE FROM episodes WHERE id = ?", (i,))
            if self.fts:
                self.conn.execute("DELETE FROM episodes_fts WHERE id = ?", (i,))
        self.conn.commit()
        return len(ids)

    def count(self, agent: str | None = None) -> int:
        if agent:
            return int(self.conn.execute("SELECT COUNT(*) FROM episodes WHERE agent = ?", (agent,)).fetchone()[0])
        return int(self.conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])

    def recent(self, limit: int = 20, agent: str | None = None) -> list[Episode]:
        if agent:
            rows = self.conn.execute("SELECT * FROM episodes WHERE agent = ? ORDER BY ts DESC LIMIT ?", (agent, limit))
        else:
            rows = self.conn.execute("SELECT * FROM episodes ORDER BY ts DESC LIMIT ?", (limit,))
        return [_row_to_episode(r) for r in rows]

    def recall(self, agent: str, query: str, *, k: int = 3, min_similarity: float = 0.45, exclude_run: str = "") -> list[Episode]:
        """The k most similar unrated-or-good episodes of this agent. Vectors when present, else FTS."""
        if not query.strip():
            return []
        vector_hits = self._recall_vector(agent, query, k, min_similarity) if self.embedder is not None else []
        hits = vector_hits or self._recall_fts(agent, query, k)
        hits = [h for h in hits if h.run_path != exclude_run or not exclude_run]
        # good ratings first, then score; one episode per distinct request
        hits.sort(key=lambda e: (e.rating, e.score), reverse=True)
        seen: set[str] = set()
        unique = []
        for h in hits:
            key = " ".join(h.request.lower().split())
            if key not in seen:
                seen.add(key)
                unique.append(h)
        return unique[:k]

    def _recall_vector(self, agent: str, query: str, k: int, min_similarity: float) -> list[Episode]:
        try:
            q = self.embedder.embed([query])[0]
        except Exception:  # noqa: BLE001
            return []
        rows = self.conn.execute("SELECT * FROM episodes WHERE agent = ? AND rating >= 0 AND vector IS NOT NULL", (agent,)).fetchall()
        scored = []
        for r in rows:
            v = array("f")
            v.frombytes(r["vector"])
            sim = _cosine(q, v)
            if sim >= min_similarity:
                ep = _row_to_episode(r)
                ep.score = round(sim, 3)
                scored.append(ep)
        scored.sort(key=lambda e: e.score, reverse=True)
        return scored[:k]

    def _recall_fts(self, agent: str, query: str, k: int) -> list[Episode]:
        tokens = [t for t in re.findall(r"[A-Za-z0-9_./-]{3,}", query) if t.lower() not in _STOP]
        if not tokens:
            return []
        if self.fts:
            match = " OR ".join('"' + t.replace('"', "") + '"' for t in tokens[:24])
            try:
                rows = self.conn.execute(
                    "SELECT e.*, bm25(episodes_fts) AS rank FROM episodes_fts f JOIN episodes e ON e.id = f.id"
                    " WHERE episodes_fts MATCH ? AND e.agent = ? AND e.rating >= 0 ORDER BY rank LIMIT ?",
                    (match, agent, k * 3),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            out = []
            for r in rows:
                ep = _row_to_episode(r)
                ep.score = round(-float(r["rank"]), 3)  # bm25 is negative-better
                out.append(ep)
        else:  # plain substring scoring
            out = []
            for r in self.conn.execute("SELECT * FROM episodes WHERE agent = ? AND rating >= 0", (agent,)):
                text = (r["request"] + " " + r["answer"]).lower()
                n = sum(1 for t in tokens if t.lower() in text)
                if n:
                    ep = _row_to_episode(r)
                    ep.score = float(n)
                    out.append(ep)
            out.sort(key=lambda e: e.score, reverse=True)
        # require some real overlap with the request itself, not only the answer
        keep = []
        for ep in out:
            req = ep.request.lower()
            if sum(1 for t in tokens if t.lower() in req) >= min(2, len(tokens)):
                keep.append(ep)
        return keep[:k]


_STOP = {"the", "and", "for", "with", "that", "this", "from", "what", "which", "please", "can", "you", "about", "into", "are", "how", "does", "did", "have", "has", "was", "were", "will", "would", "should", "could", "then", "than", "them", "they", "their", "there", "here", "your", "our", "its", "it's", "not", "but", "all", "any", "some", "more", "most", "also", "just", "like", "use", "using", "give", "show", "tell", "make", "take", "look"}


def _cosine(a: Any, b: Any) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _row_to_episode(r: sqlite3.Row) -> Episode:
    return Episode(
        id=r["id"], agent=r["agent"], profile=r["profile"], ts=r["ts"], request=r["request"], answer=r["answer"],
        tools=json.loads(r["tools"] or "[]"), steps=int(r["steps"]), stop_reason=r["stop_reason"], tool_errors=int(r["tool_errors"]),
        rating=int(r["rating"]), note=r["note"], run_path=r["run_path"],
    )


# --------------------------------------------------------------- construction


def tool_summary(calls: list[ToolCall], *, arg_chars: int = 80) -> list[dict[str, Any]]:
    out = []
    for c in calls:
        args = c.args if isinstance(c.args, dict) else {}
        out.append({"name": c.name, "args": {k: _trim(str(v), arg_chars) for k, v in list(args.items())[:4]}})
    return out


_REASONING_OPENERS = re.compile(
    r"^\W*(okay|ok|alright|hmm+|well|so|let me|let's|first,? (i|let)|the user (wants|is asking|asked|has asked|needs)|i need to|i should|i'll start)\b",
    re.IGNORECASE,
)


def looks_like_reasoning(text: str) -> bool:
    """A small model's thinking leaked as the answer ("Okay, let's see. The user wants...")."""
    return bool(_REASONING_OPENERS.match((text or "").strip()[:120]))


def worth_recording(user_input: str, text: str, stop_reason: str) -> bool:
    if stop_reason != "end_turn" or len((text or "").strip()) < 20:
        return False
    if looks_like_reasoning(text):
        return False  # a leaked chain of thought is not an example to copy
    req = (user_input or "").strip()
    return len(req) >= 12 and not req.startswith("/")


def episode_from_result(agent: str, profile: str, user_input: str, result: Any, run_path: str = "") -> Episode | None:
    """Build an episode from a harness RunResult, or None when the run is not worth keeping."""
    if not worth_recording(user_input, result.text, result.stop_reason):
        return None
    return Episode(
        agent=agent, profile=profile, request=_trim(user_input, 1200), answer=_trim(result.text, 1500),
        tools=tool_summary(result.tool_calls), steps=result.steps, stop_reason=result.stop_reason,
        tool_errors=int(getattr(result, "tool_errors", 0)), run_path=run_path,
    )


def episode_from_log(path: Path, root: Path | None = None) -> Episode | None:
    """Rebuild an episode from a run log. Eval logs count only when their checks passed."""
    try:
        records = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except (OSError, json.JSONDecodeError):
        return None
    start = next((r for r in records if r.get("kind") == "start"), {})
    request = next((r for r in records if r.get("kind") == "request" and "user_input" in r), None)
    done = next((r for r in reversed(records) if r.get("kind") == "done"), None)
    if not request or not done or "stop_reason" not in done:
        return None
    agent = str(start.get("agent", ""))
    for prefix in ("eval-", "serve-", "api-", "mcp-"):
        if agent.startswith(prefix):
            agent = agent[len(prefix) :]
    checks = next((r for r in records if r.get("kind") == "checks"), None)
    if checks is not None and not checks.get("passed"):
        return None
    if (request.get("user_input") or "").strip() == "" or agent == "":
        return None
    calls = [ToolCall(id=str(r.get("id", "")), name=str(r.get("name", "")), args=r.get("args") or {}) for r in records if r.get("kind") == "tool_call"]
    errors = sum(1 for r in records if r.get("kind") == "tool_result" and r.get("is_error"))
    answer = next((r.get("text", "") for r in reversed(records) if r.get("kind") == "response" and not r.get("tool_calls")), "")
    if not worth_recording(request["user_input"], answer, done["stop_reason"]):
        return None
    rel = str(path.relative_to(root)) if root and path.is_relative_to(root) else str(path)
    ts = str(start.get("ts") or done.get("ts") or "")
    return Episode(
        agent=agent, profile=str(start.get("profile", "")), ts=ts, request=_trim(request["user_input"], 1200), answer=_trim(answer, 1500),
        tools=tool_summary(calls), steps=int(done.get("steps", 0)), stop_reason=str(done["stop_reason"]), tool_errors=errors, run_path=rel,
    )


# ------------------------------------------------------------------ rendering


def render_episodes(episodes: list[Episode], *, max_chars: int = 1800) -> str:
    if not episodes:
        return ""
    lines = ["## Similar requests you handled before", "Reuse the approach when it fits; the tool calls show what worked."]
    for ep in episodes:
        when = ep.ts[:10]
        calls = " → ".join(_render_call(t) for t in ep.tools[:5]) or "no tools"
        more = f" (+{len(ep.tools) - 5} more)" if len(ep.tools) > 5 else ""
        line = f'- {when} "{_trim(ep.request, 160)}" → {calls}{more}; {ep.steps} steps. Answer began: "{_trim(ep.answer, 200)}"'
        if ep.rating > 0:
            line += " [user rated good]"
        lines.append(line)
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[: max_chars - 1].rstrip() + "…"


def _render_call(t: dict[str, Any]) -> str:
    args = t.get("args") or {}
    inner = ", ".join(f"{k}={_trim(str(v), 40)!r}" for k, v in list(args.items())[:2])
    return f"{t['name']}({inner})"


def _trim(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def episode_dict(ep: Episode) -> dict[str, Any]:
    d = asdict(ep)
    d.pop("score", None)
    return d
