from agentkit.rag.chunk import chunk_document
from agentkit.rag.parse import Page, ParsedDoc


def make_doc(pages: list[str]) -> ParsedDoc:
    return ParsedDoc(
        doc_id="abcdef0123456789",
        title="Test Doc",
        source="/tmp/test.pdf",
        sha256="x" * 64,
        kind="pdf",
        pages=[Page(i + 1, t) for i, t in enumerate(pages)],
    )


def test_chunks_respect_target_and_track_pages():
    para = "word " * 100  # ~500 chars
    doc = make_doc(["\n\n".join([para] * 3), "\n\n".join([para] * 3)])
    chunks = chunk_document(doc, target_chars=1200, overlap_paragraphs=0)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 1300 for c in chunks)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 2
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].id == "abcdef0123456789:0000"
    assert chunks[0].embedding_text().startswith("Test Doc (p.1)\n")


def test_overlap_repeats_last_paragraph_and_no_trailing_duplicate():
    paras = [f"paragraph {i} " + "x" * 400 for i in range(5)]
    doc = make_doc(["\n\n".join(paras)])
    chunks = chunk_document(doc, target_chars=900, overlap_paragraphs=1)
    # consecutive chunks share one paragraph
    for a, b in zip(chunks, chunks[1:]):
        last_para_a = a.text.split("\n\n")[-1]
        assert b.text.startswith(last_para_a)
    # the final chunk is not just a repeat of the previous overlap
    assert chunks[-1].text != chunks[-2].text.split("\n\n")[-1]
    # every paragraph is present somewhere
    joined = "\n".join(c.text for c in chunks)
    assert all(p in joined for p in paras)


def test_long_paragraph_is_split():
    doc = make_doc(["sentence one. " * 400])  # ~5600 chars, no blank lines
    chunks = chunk_document(doc, target_chars=1800, max_chars=2400)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 2400 for c in chunks)


def test_empty_doc_yields_no_chunks():
    assert chunk_document(make_doc(["", "   "])) == []
