"""Save a Markdown note under notes/ so later agents (and the document index) can find it."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from pydantic import Field

from ..config import project_root
from ..harness.registry import tool
from ..watch.digest import slugify


@tool()
def save_note(
    title: Annotated[str, Field(description="Short note title")],
    content: Annotated[str, Field(description="Markdown body of the note")],
    tags: Annotated[str, Field(description="Comma-separated tags, e.g. atm, agents")] = "",
) -> str:
    """Save a Markdown note to notes/YYYY-MM-DD-<slug>.md and return its path."""
    root = project_root()
    notes_dir = root / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    date = datetime.now(UTC).date().isoformat()
    path = notes_dir / f"{date}-{slugify(title)}.md"
    n = 2
    while path.exists():
        path = notes_dir / f"{date}-{slugify(title)}-{n}.md"
        n += 1
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    front = ["---", f"title: {title}", f"date: {date}", f"tags: [{', '.join(tag_list)}]", "---", ""]
    path.write_text("\n".join(front) + f"# {title}\n\n{content.strip()}\n")
    return f"saved {path.relative_to(root)}"
