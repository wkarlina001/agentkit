"""Notes on disk: where they live, how they are named, listed and indexed for search."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .rag.ingest import IngestResult
from .watch.digest import slugify

_FRONT_RE = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def notes_dir(root: Path) -> Path:
    return root / "notes"


def unique_path(folder: Path, stem: str, suffix: str = ".md") -> Path:
    """`folder/stem.md`, or `-2`, `-3`... when taken."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}{suffix}"
    n = 2
    while path.exists():
        path = folder / f"{stem}-{n}{suffix}"
        n += 1
    return path


def dated_stem(title: str, date: str | None = None) -> str:
    day = date or datetime.now(UTC).date().isoformat()
    return f"{day}-{slugify(title)[:70] or 'note'}"


def frontmatter(fields: dict[str, object]) -> str:
    lines = ["---"]
    for k, v in fields.items():
        if v is None or v == "" or v == []:
            continue
        if isinstance(v, list):
            lines.append(f"{k}: [{', '.join(_yaml_scalar(str(x)) for x in v)}]")
        else:
            lines.append(f"{k}: {_yaml_scalar(str(v))}")
    lines.append("---")
    return "\n".join(lines) + "\n"


def _yaml_scalar(s: str) -> str:
    s = s.replace("\n", " ").strip()
    if not s or any(ch in s for ch in ":#[]{},&*!|>'\"%@`") or s != s.strip():
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return s


@dataclass
class NoteInfo:
    path: Path
    title: str
    date: str
    tags: list[str] = field(default_factory=list)
    kind: str = "note"
    source: str = ""
    one_line: str = ""


def parse_frontmatter(text: str) -> dict[str, str]:
    m = _FRONT_RE.match(text)
    if not m:
        return {}
    out: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            out[k.strip()] = v.strip().strip('"')
    return out


def read_note_info(path: Path) -> NoteInfo:
    text = path.read_text(encoding="utf-8", errors="replace")
    fm = parse_frontmatter(text)
    title = fm.get("title") or next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), path.stem)
    tags_raw = fm.get("tags", "")
    tags = [t.strip().strip("'\"") for t in tags_raw.strip("[]").split(",") if t.strip()]
    one = ""
    m = re.search(r"\*\*One line:\*\*\s*(.+)", text)
    if m:
        one = m.group(1).strip()
    return NoteInfo(
        path=path,
        title=title,
        date=fm.get("date") or datetime.fromtimestamp(path.stat().st_mtime).date().isoformat(),
        tags=tags,
        kind=fm.get("type", "note"),
        source=fm.get("source", ""),
        one_line=one,
    )


def list_notes(root: Path, *, since: str | None = None, tag: str | None = None, kind: str | None = None) -> list[NoteInfo]:
    """Notes newest first, optionally filtered by date (YYYY-MM-DD or YYYY-MM), tag or type."""
    folder = notes_dir(root)
    if not folder.exists():
        return []
    infos = [read_note_info(p) for p in folder.rglob("*.md") if p.is_file() and not p.name.startswith(".")]
    if since:
        infos = [n for n in infos if n.date >= since]
    if tag:
        t = tag.lower()
        infos = [n for n in infos if any(t == x.lower() for x in n.tags)]
    if kind:
        infos = [n for n in infos if n.kind == kind]
    infos.sort(key=lambda n: (n.date, n.path.name), reverse=True)
    return infos


def index_paths(root: Path, paths: list[Path], *, force: bool = False) -> list[IngestResult]:
    """Index notes into the document store so doc-qa can find them. Never raises."""
    from .rag.ingest import ingest_paths
    from .rag.service import get_rag_service

    try:
        svc = get_rag_service(root, with_reranker=False)
        return ingest_paths(
            paths, svc.store, svc.embedder, chunk_chars=svc.cfg.chunk_chars, overlap_paragraphs=svc.cfg.chunk_overlap_paragraphs, force=force
        )
    except Exception as e:  # noqa: BLE001 - indexing is best effort; the note is already on disk
        return [IngestResult(str(p), "error", error=f"{type(e).__name__}: {e}") for p in paths]
