"""Turn files into pages of clean text.

PDF via PyMuPDF (block order, de-hyphenated). Markdown and text files are
split into pseudo-pages so page citations still mean something.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}
_TEXT_PAGE_CHARS = 8000


@dataclass
class Page:
    number: int
    text: str


@dataclass
class ParsedDoc:
    doc_id: str
    title: str
    source: str
    sha256: str
    kind: str
    pages: list[Page]

    @property
    def n_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def parse_file(path: Path) -> ParsedDoc:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"unsupported file type '{ext}': {path}")
    sha = file_sha256(path)
    if ext == ".pdf":
        title, pages = _parse_pdf(path)
    else:
        title, pages = _parse_text(path)
    return ParsedDoc(
        doc_id=sha[:16],
        title=(title or path.stem).strip(),
        source=str(path.resolve()),
        sha256=sha,
        kind=ext.lstrip("."),
        pages=pages,
    )


# ------------------------------------------------------------------------- pdf


def _parse_pdf(path: Path) -> tuple[str, list[Page]]:
    import pymupdf

    pages: list[Page] = []
    with pymupdf.open(path) as doc:
        title = ((doc.metadata or {}).get("title") or "").strip()
        for i, page in enumerate(doc, start=1):
            blocks = page.get_text("blocks")
            paragraphs = []
            for block in blocks:
                if len(block) >= 7 and block[6] != 0:  # 0 = text block, 1 = image
                    continue
                text = _clean_block(block[4])
                if text:
                    paragraphs.append(text)
            pages.append(Page(number=i, text="\n\n".join(paragraphs)))
        if len(title) < 4 and len(doc) > 0:
            title = _title_from_fonts(doc[0])
    if len(title) < 4 and pages:
        title = _guess_title(pages[0].text)
    return title, pages


def _title_from_fonts(page) -> str:  # noqa: ANN001 - pymupdf Page
    """The largest-font text block on the first page is almost always the title."""
    try:
        layout = page.get_text("dict")
    except Exception:  # noqa: BLE001
        return ""
    # Work per line: a block can merge a small header with the title underneath it.
    candidates: list[tuple[float, float, float, str]] = []  # (font size, y, x, text)
    for block in layout.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            direction = line.get("dir", (1.0, 0.0))
            if abs(float(direction[0])) < 0.9:  # vertical text such as the arXiv stamp
                continue
            spans = line.get("spans", [])
            text = _clean_block("".join(s.get("text", "") for s in spans))
            if not (2 <= len(text) <= 200) or text.lower().startswith("arxiv:"):
                continue
            size = max((float(s.get("size", 0)) for s in spans), default=0.0)
            x0, y0, _, _ = line.get("bbox", (0, 0, 0, 0))
            candidates.append((size, float(y0), float(x0), text))
    if not candidates:
        return ""
    top = max(c[0] for c in candidates)
    # A title often spans several lines at the same size; join them in reading order.
    parts = [c[3] for c in sorted(candidates, key=lambda c: (c[1], c[2])) if c[0] >= top - 0.5]
    title = " ".join(parts).strip()
    return title[:250] if len(title) >= 10 else ""


def _clean_block(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate line breaks
    text = re.sub(r"\s*\n\s*", " ", text)  # visual line breaks inside a block
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _guess_title(first_page: str) -> str:
    for para in first_page.split("\n\n"):
        candidate = para.strip()
        if 10 <= len(candidate) <= 160 and not candidate.lower().startswith(("arxiv", "abstract")):
            return candidate
    return ""


# ------------------------------------------------------------------------ text


def _parse_text(path: Path) -> tuple[str, list[Page]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    title = ""
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            break
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pages: list[Page] = []
    buf: list[str] = []
    size = 0
    for para in paragraphs:
        if buf and size + len(para) > _TEXT_PAGE_CHARS:
            pages.append(Page(len(pages) + 1, "\n\n".join(buf)))
            buf, size = [], 0
        buf.append(para)
        size += len(para)
    if buf:
        pages.append(Page(len(pages) + 1, "\n\n".join(buf)))
    if not pages:
        pages.append(Page(1, ""))
    return title, pages
