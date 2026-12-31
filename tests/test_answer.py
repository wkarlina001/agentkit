from agentkit.llm.base import Capabilities, Message, Response, Usage
from agentkit.rag.answer import (
    answer_with_passages,
    check_citations,
    check_page_citations,
    fits_context,
    format_passages,
)
from agentkit.rag.retrieve import Hit


def hit(n: int, text: str, page: int = 1) -> Hit:
    return Hit(
        chunk={
            "id": f"doc:{n:04d}",
            "doc_id": "doc",
            "doc_title": "Paper",
            "source": "/tmp/paper.pdf",
            "page_start": page,
            "page_end": page,
            "text": text,
        },
        score=1.0,
    )


def test_check_citations_drops_invalid_and_orders_cited():
    text = "Delay grew [2]. Capacity fell [7]. Both matter [1, 2]; see also [3,9]."
    cleaned, cited, dropped = check_citations(text, {1, 2, 3})
    assert cleaned == "Delay grew [2]. Capacity fell. Both matter [1][2]; see also [3]."
    assert cited == [2, 1, 3]
    assert dropped == [7, 9]


def test_check_page_citations():
    cleaned, cited, dropped = check_page_citations("Found on [p.3] and [P. 12] but not [p.99].", {3, 12})
    assert cleaned == "Found on [p.3] and [p.12] but not."
    assert cited == [3, 12] and dropped == [99]


def test_format_passages_numbering_and_labels():
    passages, sources = format_passages([hit(1, "alpha", 4), hit(2, "beta", 5)])
    assert passages.startswith("[1] Paper, p.4 (paper.pdf)\nalpha")
    assert "[2] Paper, p.5 (paper.pdf)\nbeta" in passages
    assert [s.n for s in sources] == [1, 2]


class FakeProvider:
    name = "fake"
    model = "fake"
    capabilities = Capabilities()

    def __init__(self, text: str):
        self.text = text
        self.last_system = ""
        self.last_user = ""

    def complete(self, *, system, messages: list[Message], tools=None, max_tokens=None):
        self.last_system = system
        self.last_user = messages[-1].content
        return Response(text=self.text, tool_calls=[], usage=Usage(input_tokens=5, output_tokens=5), stop_reason="end_turn")


def test_answer_with_passages_checks_citations():
    provider = FakeProvider("The method is X [1]. Unsupported claim [4].")
    ans = answer_with_passages("What is the method?", [hit(1, "The method is X."), hit(2, "Other.")], provider)
    assert ans.mode == "rag"
    assert ans.text == "The method is X [1]. Unsupported claim."
    assert ans.cited == [1] and ans.dropped_citations == [4]
    assert [s.n for s in ans.cited_sources()] == [1]
    assert "Passages:" in provider.last_user and "Question: What is the method?" in provider.last_user
    assert "[1] Paper, p.1" in provider.last_user


def test_answer_with_no_hits():
    ans = answer_with_passages("q", [], FakeProvider("ignored"))
    assert "No passages" in ans.text and ans.sources == []


def test_fits_context():
    assert fits_context(4_000, 16_384)  # ~1k tokens
    assert not fits_context(60_000, 16_384)  # ~15k tokens
    assert fits_context(60_000, 1_000_000)
