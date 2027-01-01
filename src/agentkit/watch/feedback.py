"""Your verdicts on digest items: recorded once, used twice.

- The triage prompt quotes recent verdicts as calibration examples, so the scorer learns your
  taste instead of guessing it.
- `agentkit evals run triage` scores the model against every verdict (with that item left out
  of the examples), so you can see whether a model agrees with you.

Stored in memory/triage-feedback.yaml: a plain list you can edit by hand.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

FEEDBACK_FILE = Path("memory") / "triage-feedback.yaml"
VERDICTS = ("good", "bad")


@dataclass
class Feedback:
    title: str
    url: str
    verdict: str  # good: worth keeping | bad: should not have been kept
    date: str = ""
    digest: str = ""
    source: str = ""
    summary: str = ""
    model_score: int | None = None
    model_topic: str = ""
    topic: str = ""  # your correction of the topic id, when given
    note: str = ""

    def key(self) -> str:
        return self.url or self.title


def feedback_path(root: Path) -> Path:
    return root / FEEDBACK_FILE


def load_feedback(root: Path) -> list[Feedback]:
    path = feedback_path(root)
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text()) or []
    if isinstance(raw, dict):
        raw = raw.get("feedback") or []
    names = {f.name for f in fields(Feedback)}
    out: list[Feedback] = []
    for r in raw:
        if not isinstance(r, dict) or not r.get("title") or r.get("verdict") not in VERDICTS:
            continue
        kw = {k: v for k, v in r.items() if k in names and v is not None}
        kw.setdefault("url", "")
        out.append(Feedback(**kw))
    return out


def save_feedback(root: Path, entries: list[Feedback]) -> Path:
    path = feedback_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in entries:
        d = asdict(e)
        rows.append({k: v for k, v in d.items() if v not in ("", None)})
    header = (
        "# Your verdicts on digest items (agentkit watch feedback). Recent ones are quoted to the\n"
        "# triage model as examples; all of them are eval cases for `agentkit evals run triage`.\n"
        "# Safe to edit: verdict is good|bad, topic is an optional correction (a topic id or 'none').\n"
    )
    path.write_text(header + yaml.safe_dump(rows, sort_keys=False, allow_unicode=True, width=100))
    return path


def add_feedback(root: Path, new: list[Feedback]) -> list[Feedback]:
    """Merge new verdicts into the file; a new verdict on the same item replaces the old one."""
    current = load_feedback(root)
    replace = {e.key(): e for e in new}
    merged = [e for e in current if e.key() not in replace] + list(replace.values())
    save_feedback(root, merged)
    return merged


def pick_examples(entries: list[Feedback], limit: int = 12) -> list[Feedback]:
    """Newest first, alternating bad and good so both kinds of mistake are represented."""
    ordered = sorted(entries, key=lambda e: e.date, reverse=True)
    bad = [e for e in ordered if e.verdict == "bad"]
    good = [e for e in ordered if e.verdict == "good"]
    out: list[Feedback] = []
    while len(out) < limit and (bad or good):
        if bad:
            out.append(bad.pop(0))
        if good and len(out) < limit:
            out.append(good.pop(0))
    return out


def render_feedback(entries: list[Feedback], *, min_score: int = 7, limit: int = 12) -> str:
    """The calibration block appended to the triage system prompt."""
    chosen = pick_examples(entries, limit)
    if not chosen:
        return ""
    lines = ["Past verdicts from the user on earlier items. Score similar items the same way:"]
    for e in chosen:
        head = f'- "{_trim(e.title, 90)}"'
        if e.source:
            head += f" ({e.source}"
            head += f", model gave {e.model_score})" if e.model_score is not None else ")"
        if e.verdict == "bad":
            verdict = f"NOT relevant, score {max(0, min_score - 3)} or lower"
        else:
            verdict = f"relevant, score {min_score} or higher"
        if e.topic:
            verdict += f"; topic {e.topic}"
        line = f"{head} → {verdict}"
        if e.note:
            line += f". {_trim(e.note, 120)}"
        lines.append(line)
    return "\n".join(lines)


def _trim(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"
