"""LanceDB round trip and file parsing, all local, with fake 4-d vectors."""

from pathlib import Path

import pytest

from agentkit.rag.chunk import chunk_document
from agentkit.rag.ingest import ingest_paths
from agentkit.rag.parse import parse_file
from agentkit.rag.store import Store


class FakeEmbedder:
    model = "fake"

    def embed(self, texts):
        # deterministic: direction depends on whether the text mentions "radar"
        return [[1.0, 0.0, 0.0, 0.0] if "radar" in t.lower() else [0.0, 1.0, 0.0, 0.0] for t in texts]


def write_md(path: Path, title: str, paras: list[str]) -> Path:
    path.write_text(f"# {title}\n\n" + "\n\n".join(paras))
    return path


def make_pdf(path: Path, pages: list[str], title_lines: list[str] | None = None) -> Path:
    import pymupdf

    doc = pymupdf.open()
    for i, text in enumerate(pages):
        page = doc.new_page()
        y = 72
        if i == 0 and title_lines:
            page.insert_text((72, 60), "Journal of Tests 1(2) 2026", fontsize=9)  # header, small font
            for line in title_lines:
                page.insert_text((72, y), line, fontsize=20)
                y += 40
        page.insert_text((72, y + 20), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def test_parse_markdown_and_pdf(tmp_path):
    md = write_md(tmp_path / "notes.md", "Radar Notes", ["Primary radar detects aircraft.", "Secondary radar uses transponders."])
    doc = parse_file(md)
    assert doc.title == "Radar Notes" and doc.kind == "md" and len(doc.pages) == 1
    assert "transponders" in doc.pages[0].text
    assert len(doc.doc_id) == 16

    pdf = make_pdf(
        tmp_path / "paper.pdf",
        ["Introduction to wake turbulence separation.", "Results on runway capacity."],
        title_lines=["Separation Standards for", "Urban Air Mobility"],
    )
    pdoc = parse_file(pdf)
    assert pdoc.kind == "pdf" and len(pdoc.pages) == 2
    assert "wake turbulence" in pdoc.pages[0].text
    assert "runway capacity" in pdoc.pages[1].text
    # largest-font blocks on page one, joined in reading order, header ignored
    assert pdoc.title == "Separation Standards for Urban Air Mobility"


def test_store_roundtrip_and_search(tmp_path):
    store = Store(tmp_path / "db")
    md = write_md(
        tmp_path / "radar.md",
        "Radar Notes",
        ["Primary radar detects aircraft by reflection.", "Weather today is sunny with light wind."],
    )
    doc = parse_file(md)
    chunks = chunk_document(doc, target_chars=60, overlap_paragraphs=0)
    assert len(chunks) == 2
    vectors = FakeEmbedder().embed([c.embedding_text() for c in chunks])
    store.upsert_document(doc, chunks, vectors)
    store.refresh_fts()

    assert store.stats() == {"docs": 1, "pages": 1, "chunks": 2}
    assert store.list_docs()[0]["title"] == "Radar Notes"
    assert store.find_docs("radar")[0]["doc_id"] == doc.doc_id
    assert store.is_current(doc.doc_id, doc.sha256)

    vec_hits = store.vector_search([1.0, 0.0, 0.0, 0.0], k=2)
    assert "radar" in vec_hits[0]["text"].lower()
    assert "vector" not in vec_hits[0]

    fts_hits = store.fts_search("sunny wind", k=5)
    assert fts_hits and "sunny" in fts_hits[0]["text"]
    assert store.fts_search("!!!", k=5) == []

    pages = store.get_pages(doc.doc_id, 1, 1)
    assert len(pages) == 1 and "Primary radar" in pages[0]["text"]

    # filtering to an unknown doc returns nothing; re-upsert replaces rather than duplicates
    assert store.vector_search([1.0, 0.0, 0.0, 0.0], k=2, doc_ids=["0000000000000000"]) == []
    store.upsert_document(doc, chunks, vectors)
    assert store.stats()["chunks"] == 2
    store.delete_document(doc.doc_id)
    assert store.stats() == {"docs": 0, "pages": 0, "chunks": 0}


def test_ingest_skips_unchanged_and_detects_updates(tmp_path):
    store = Store(tmp_path / "db")
    folder = tmp_path / "docs"
    folder.mkdir()
    write_md(folder / "a.md", "A", ["Radar one.", "Radar two."])
    (folder / "ignored.bin").write_bytes(b"\x00")

    first = ingest_paths([folder], store, FakeEmbedder(), chunk_chars=100)
    assert [r.status for r in first] == ["added"]
    second = ingest_paths([folder], store, FakeEmbedder(), chunk_chars=100)
    assert [r.status for r in second] == ["unchanged"]

    write_md(folder / "a.md", "A", ["Radar one.", "Radar two.", "Radar three."])
    third = ingest_paths([folder], store, FakeEmbedder(), chunk_chars=100)
    # content changed => new sha => new doc id, so it is "added"; the stale one remains
    assert third[0].status == "added"
    assert store.stats()["docs"] == 2


@pytest.mark.parametrize("name", ["x.docx", "y.pptx"])
def test_unsupported_types_are_skipped(tmp_path, name):
    store = Store(tmp_path / "db")
    (tmp_path / name).write_bytes(b"zz")
    results = ingest_paths([tmp_path / name], store, FakeEmbedder())
    assert results[0].status == "skipped"
