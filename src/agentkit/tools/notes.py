"""Note tools: save free-form notes, write paper notes, list what was read. Notes are indexed
into the document store so doc-qa can answer "what did I read about X"."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field

from ..config import load_memory_profile, load_models, project_root, resolve_profile
from ..harness.registry import tool
from ..notes import dated_stem, frontmatter, index_paths, list_notes as _list_notes, notes_dir, unique_path


def _index_message(root: Path, path: Path) -> str:
    res = index_paths(root, [path])
    if res and res[0].status in ("added", "updated", "unchanged"):
        return f"indexed ({res[0].n_chunks} chunks)"
    return f"not indexed: {res[0].error if res else 'unknown error'}"


@tool()
def save_note(
    title: Annotated[str, Field(description="Short note title")],
    content: Annotated[str, Field(description="Markdown body of the note")],
    tags: Annotated[str, Field(description="Comma-separated tags, e.g. atm, agents")] = "",
) -> str:
    """Save a Markdown note to notes/ (indexed for later search) and return its path."""
    root = project_root()
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    path = unique_path(notes_dir(root), dated_stem(title))
    front = frontmatter({"title": title, "type": "note", "date": path.name[:10], "tags": tag_list})
    path.write_text(front + f"\n# {title}\n\n{content.strip()}\n", encoding="utf-8")
    return f"saved {path.relative_to(root)}; {_index_message(root, path)}"


@tool()
def write_paper_note(
    source: Annotated[str, Field(description="arXiv link or id, PDF or article URL, or a local .pdf/.md/.txt path")],
    tags: Annotated[str, Field(description="Extra comma-separated tags")] = "",
) -> str:
    """Read a paper or article and write a structured note (problem, method, data, results, limitations, relevance) to notes/papers/, indexed for search."""
    from ..llm import make_provider
    from ..tasks.papernotes import make_paper_note

    root = project_root()
    prof = resolve_profile(load_models(root), None, None)
    provider = make_provider(prof)
    res = make_paper_note(
        source, root, provider, memory_profile=load_memory_profile(root), tags=[t.strip() for t in tags.split(",") if t.strip()]
    )
    status = "indexed" if res.indexed and res.indexed.status != "error" else "saved, not indexed"
    lines = [
        f"{status}: {res.path.relative_to(root)}",
        f"title: {res.meta.title}",
        f"one line: {res.fields.get('one_line', '')}",
        f"tags: {', '.join(res.fields.get('tags', []))}",
    ]
    if res.warnings:
        lines.append("warnings: " + "; ".join(res.warnings))
    return "\n".join(lines)


@tool(read_only=True)
def list_notes(
    since: Annotated[str | None, Field(description="Only notes dated on or after this (YYYY-MM-DD or YYYY-MM)")] = None,
    tag: Annotated[str | None, Field(description="Only notes carrying this tag")] = None,
    limit: Annotated[int, Field(ge=1, le=200)] = 30,
) -> str:
    """List saved notes and paper notes, newest first, with date, title, tags and one-line summary."""
    root = project_root()
    infos = _list_notes(root, since=since, tag=tag)[:limit]
    if not infos:
        return "No notes yet. write_paper_note makes one from a paper link; save_note stores free text."
    rows = []
    for n in infos:
        tags = f" [{', '.join(n.tags)}]" if n.tags else ""
        one = f"\n    {n.one_line}" if n.one_line else ""
        rows.append(f"- {n.date} · {n.kind} · {n.title}{tags} · {n.path.relative_to(root)}{one}")
    return "\n".join(rows)
