"""Memory tools: edit memory/profile.md, which is injected into every system prompt.

Small on purpose: everything written here costs tokens on every future call, so `remember`
reports the profile's size and the tool asks for confirmation before writing.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from pydantic import Field

from ..config import project_root
from ..harness.registry import tool

REMEMBER_HEADING = "# Remembered"
SIZE_WARN_CHARS = 4000


def profile_path(root: Path) -> Path:
    return root / "memory" / "profile.md"


def _normalise(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower().rstrip(".")


def remember_fact(root: Path, fact: str, section: str = REMEMBER_HEADING) -> tuple[bool, Path, int]:
    """Append `- YYYY-MM-DD: fact` under the section (created if missing). Returns (added, path, size)."""
    fact = re.sub(r"\s+", " ", fact).strip()
    if not fact:
        raise ValueError("nothing to remember")
    path = profile_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else "# Profile\n"
    heading = section if section.startswith("#") else f"# {section}"
    existing = [_normalise(re.sub(r"^- (\d{4}-\d{2}-\d{2}: )?", "", ln)) for ln in text.splitlines() if ln.startswith("- ")]
    if _normalise(fact) in existing:
        return False, path, len(text)
    entry = f"- {datetime.now(UTC).date().isoformat()}: {fact}"
    if heading in text.splitlines():
        lines = text.rstrip("\n").splitlines()
        idx = lines.index(heading)
        end = next((i for i in range(idx + 1, len(lines)) if lines[i].startswith("# ")), len(lines))
        while end > idx + 1 and not lines[end - 1].strip():
            end -= 1
        lines.insert(end, entry)
        text = "\n".join(lines) + "\n"
    else:
        text = text.rstrip("\n") + f"\n\n{heading}\n\n{entry}\n"
    path.write_text(text, encoding="utf-8")
    return True, path, len(text)


def forget_fact(root: Path, needle: str) -> tuple[int, Path]:
    """Remove remembered bullets containing `needle` (case-insensitive). Returns (removed, path)."""
    path = profile_path(root)
    if not path.exists():
        return 0, path
    lines = path.read_text(encoding="utf-8").splitlines()
    kept: list[str] = []
    removed = 0
    in_section = False
    for ln in lines:
        if ln.startswith("# "):
            in_section = ln.strip() == REMEMBER_HEADING
        if in_section and ln.startswith("- ") and needle.lower() in ln.lower():
            removed += 1
            continue
        kept.append(ln)
    if removed:
        path.write_text("\n".join(kept).rstrip("\n") + "\n", encoding="utf-8")
    return removed, path


@tool(requires_confirmation=True)
def remember(
    fact: Annotated[str, Field(description="One short, durable fact about the user, their work or preferences")],
    section: Annotated[str, Field(description="Heading to file it under; default 'Remembered'")] = "Remembered",
) -> str:
    """Store a durable fact in memory/profile.md so every future conversation knows it. Use sparingly; one sentence."""
    root = project_root()
    added, path, size = remember_fact(root, fact, section)
    rel = path.relative_to(root)
    if not added:
        return f"already in {rel}; nothing written"
    msg = f"remembered in {rel} ({size:,} chars)"
    if size > SIZE_WARN_CHARS:
        msg += f". The profile is getting long; it is sent with every request. Consider trimming it."
    return msg


@tool(requires_confirmation=True)
def forget(
    text: Annotated[str, Field(description="Text that the remembered fact contains")],
) -> str:
    """Remove remembered facts from memory/profile.md that contain the given text."""
    root = project_root()
    removed, path = forget_fact(root, text)
    return f"removed {removed} remembered fact(s) from {path.relative_to(root)}" if removed else "no remembered fact matches"
