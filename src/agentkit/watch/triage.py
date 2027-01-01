"""Relevance triage: a model scores each new item against the watch topics and the user profile."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..llm.base import Message, Provider, Usage
from .config import Topic
from .items import Item

SYSTEM_TRIAGE = """You are a research triage assistant for one user. You rate how relevant each new item
(paper, article, post or repository) is to the user's watch topics and work.
Scoring: 9-10 directly about a watch topic and clearly useful to the user; 7-8 on topic and worth a
look; 5-6 loosely related; 0-4 unrelated or generic news. Judge from the title and summary only.
Reply with JSON only, no prose, one rating per item in the same order:
{"ratings": [{"n": 1, "score": 8, "topic": "<topic id or none>", "why": "<one short sentence>"}, ...]}"""

# Grammar for servers with structured outputs; small models then cannot drift into prose.
TRIAGE_SCHEMA: dict[str, Any] = {
    "title": "triage",
    "type": "object",
    "properties": {
        "ratings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "score": {"type": "integer", "minimum": 0, "maximum": 10},
                    "topic": {"type": "string"},
                    "why": {"type": "string"},
                },
                "required": ["n", "score", "topic", "why"],
            },
        }
    },
    "required": ["ratings"],
}


@dataclass
class Triaged:
    item: Item
    score: int | None  # None when the model gave no usable rating
    topic: str = ""
    why: str = ""

    def effective_score(self) -> int:
        return self.score if self.score is not None else -1


def render_topics(topics: list[Topic]) -> str:
    """Top-level topics with their sub-topics indented, plus the rule for choosing an id."""
    top_ids = {t.id for t in topics if not t.parent}
    lines: list[str] = []
    has_sub = False
    for t in topics:
        if t.parent and t.parent in top_ids:
            continue  # rendered under its parent
        lines.append("- " + f"{t.id}: {t.name}. {t.description}".strip())
        for s in topics:
            if s.parent == t.id:
                has_sub = True
                lines.append("    - " + f"{s.id}: {s.name}. {s.description}".strip())
    if has_sub:
        lines.append('Topic id: use the most specific sub-topic id that fits; the parent id when no sub-topic fits; "none" when off topic.')
    return "\n".join(lines)


def trim(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def render_items(items: list[Item], *, start: int = 1, summary_chars: int = 600) -> str:
    blocks = []
    for i, it in enumerate(items, start=start):
        head = f"[{i}] {it.title} — {it.short_source()}" + (f", {it.published}" if it.published else "")
        body = trim(it.summary, summary_chars)
        blocks.append(f"{head}\n{body}" if body else head)
    return "\n\n".join(blocks)


# -------------------------------------------------------------------- parsing


def extract_json(text: str) -> Any | None:
    """Pull the first JSON value out of a model reply that may contain fences or prose."""
    if not text:
        return None
    candidates: list[str] = []
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.append(fence.group(1))
    for opener, closer in (("[", "]"), ("{", "}")):
        a, b = text.find(opener), text.rfind(closer)
        if a != -1 and b > a:
            candidates.append(text[a : b + 1])
    for cand in candidates:
        for attempt in (cand, re.sub(r",\s*([\]}])", r"\1", cand)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                continue
    # Last resort: individual objects.
    objs = []
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            objs.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            continue
    return objs or None


def parse_triage(text: str, n_items: int, topic_ids: set[str]) -> dict[int, dict[str, Any]]:
    data = extract_json(text)
    if isinstance(data, dict):
        data = data.get("ratings") or data.get("items") or data.get("results") or [data]
    out: dict[int, dict[str, Any]] = {}
    if not isinstance(data, list):
        return out
    for pos, obj in enumerate(data, start=1):
        if not isinstance(obj, dict):
            continue
        try:
            n = int(obj.get("n", pos))
        except (TypeError, ValueError):
            n = pos
        if not 1 <= n <= n_items or n in out:
            continue
        score: int | None
        try:
            score = max(0, min(10, int(round(float(obj.get("score"))))))
        except (TypeError, ValueError):
            score = None
        topic = str(obj.get("topic") or "").strip()
        if topic not in topic_ids:
            topic = ""
        out[n] = {"score": score, "topic": topic, "why": trim(str(obj.get("why") or ""), 240)}
    return out


# --------------------------------------------------------------------- triage


def triage(
    items: list[Item],
    topics: list[Topic],
    profile_text: str,
    provider: Provider,
    *,
    batch_size: int = 10,
    effort: str | None = "none",
    on_progress: Callable[[int, int], None] | None = None,
    on_reply: Callable[[str, int, int], None] | None = None,
    feedback: list[Any] | None = None,
    min_score: int = 7,
) -> tuple[list[Triaged], Usage]:
    """Score items in batches. A batch whose reply cannot be parsed is retried once in halves.

    `on_reply(raw_text, n_parsed, n_items)` is called per model reply, for run logs.
    `feedback` (watch.feedback.Feedback entries) adds the user's past verdicts as examples.
    """
    usage = Usage()
    topic_ids = {t.id for t in topics}
    system = SYSTEM_TRIAGE + "\n\nWatch topics:\n" + render_topics(topics)
    if profile_text:
        system += "\n\nAbout the user:\n" + profile_text
    if feedback:
        from .feedback import render_feedback

        block = render_feedback(feedback, min_score=min_score)
        if block:
            system += "\n\n" + block
    results: list[Triaged] = []

    def score_batch(batch: list[Item], allow_split: bool) -> list[Triaged]:
        user = f"Rate these {len(batch)} items.\n\n{render_items(batch)}\n\nJSON with {len(batch)} ratings:"
        resp = provider.complete(
            system=system, messages=[Message(role="user", content=user)], effort=effort, json_schema=TRIAGE_SCHEMA
        )
        usage.add(resp.usage)
        parsed = parse_triage(resp.text, len(batch), topic_ids)
        if on_reply:
            on_reply(resp.text, len(parsed), len(batch))
        if len(parsed) < max(1, len(batch) // 2) and allow_split and len(batch) > 1:
            mid = len(batch) // 2
            return score_batch(batch[:mid], False) + score_batch(batch[mid:], False)
        out = []
        for i, it in enumerate(batch, start=1):
            p = parsed.get(i)
            if p is None:
                out.append(Triaged(item=it, score=None, topic=it.topic))
            else:
                out.append(Triaged(item=it, score=p["score"], topic=p["topic"] or it.topic, why=p["why"]))
        return out

    done = 0
    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        results.extend(score_batch(batch, True))
        done += len(batch)
        if on_progress:
            on_progress(done, len(items))
    return results, usage
