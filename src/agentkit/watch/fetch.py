"""Fetch a web page or PDF and return clean main text, with an on-disk cache."""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

from .seen import SeenStore
from .sources import USER_AGENT, strip_html

_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
MAX_PDF_PAGES = 30


@dataclass
class Page:
    url: str
    title: str
    text: str
    from_cache: bool = False
    error: str | None = None

    def ok(self) -> bool:
        return self.error is None and bool(self.text.strip())


def extract_text(content: bytes, content_type: str, url: str = "") -> tuple[str, str]:
    """Return (title, text) from raw bytes. PDFs via PyMuPDF, HTML via trafilatura."""
    ctype = (content_type or "").lower()
    looks_pdf = "pdf" in ctype or content[:5] == b"%PDF-"
    if looks_pdf:
        import pymupdf

        doc = pymupdf.open(stream=content, filetype="pdf")
        try:
            pages = [doc[i].get_text("text") for i in range(min(doc.page_count, MAX_PDF_PAGES))]
            title = (doc.metadata or {}).get("title") or ""
        finally:
            doc.close()
        text = "\n\n".join(p.strip() for p in pages if p.strip())
        first_line = text.strip().splitlines()[0] if text.strip() else ""
        return (title or first_line[:200]), text

    try:
        html_text = content.decode("utf-8")
    except UnicodeDecodeError:
        html_text = content.decode("latin-1", errors="replace")

    if "json" in ctype or "text/plain" in ctype:
        return "", html_text

    import trafilatura

    text = ""
    try:
        text = trafilatura.extract(html_text, url=url or None, include_comments=False, include_tables=True, output_format="txt") or ""
    except Exception:  # noqa: BLE001 - fall back to a crude strip below
        text = ""
    title = ""
    try:
        meta = trafilatura.extract_metadata(html_text)
        title = (meta.title if meta else "") or ""
    except Exception:  # noqa: BLE001
        title = ""
    if not title:
        m = _TITLE_RE.search(html_text)
        title = strip_html(m.group(1)) if m else ""
    if not text:
        body = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html_text, flags=re.IGNORECASE | re.DOTALL)
        text = strip_html(body)
    return title, text


def fetch_page(
    url: str,
    *,
    client: httpx.Client | None = None,
    cache: SeenStore | None = None,
    max_chars: int = 8000,
    max_age_days: int = 7,
) -> Page:
    if cache is not None:
        hit = cache.cache_get(url, max_age_days=max_age_days)
        if hit is not None:
            return Page(url=url, title=hit["title"], text=hit["text"][:max_chars], from_cache=True)

    own = client is None
    client = client or httpx.Client(timeout=25.0, follow_redirects=True, headers={"User-Agent": USER_AGENT})
    try:
        r = client.get(url, headers={"Accept": "text/html,application/xhtml+xml,application/pdf,*/*"})
    except httpx.HTTPError as e:
        return Page(url=url, title="", text="", error=f"network error: {e}")
    finally:
        if own:
            client.close()
    if r.status_code >= 400:
        return Page(url=url, title="", text="", error=f"HTTP {r.status_code}")
    try:
        title, text = extract_text(r.content, r.headers.get("content-type", ""), url)
    except Exception as e:  # noqa: BLE001 - unreadable content is a per-page error
        return Page(url=url, title="", text="", error=f"could not extract text: {type(e).__name__}: {e}")
    text = text.strip()
    if cache is not None and text:
        cache.cache_put(url, title, text[:200_000])
    return Page(url=url, title=title, text=text[:max_chars])
