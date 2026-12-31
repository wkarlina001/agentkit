import json
from pathlib import Path

import pytest

from agentkit.llm.base import Capabilities, Response, Usage
from agentkit.tasks.papernotes import (
    NOTE_SCHEMA,
    PaperMeta,
    arxiv_metadata,
    load_source,
    make_paper_note,
    render_note,
    resolve_source,
    text_budget,
    trim_text,
    write_note_fields,
)

ARXIV_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2605.29543v2</id>
    <published>2026-05-28T10:00:00Z</published>
    <title>SCOPE: A Lightweight-training LLM Framework for\n  Air Traffic Control Readback Monitoring</title>
    <summary>We detect anomalous readbacks.</summary>
    <author><name>A. Author</name></author><author><name>B. Author</name></author>
    <arxiv:doi>10.1000/xyz</arxiv:doi>
    <category term="cs.CL"/><category term="eess.AS"/>
  </entry>
</feed>"""


class FakeProvider:
    name = "fake"
    model = "fake-8b"

    def __init__(self, reply: str, context_window: int = 16384):
        self.reply = reply
        self.calls = []
        self.capabilities = Capabilities(context_window=context_window)

    def complete(self, *, system, messages, tools=None, max_tokens=None, effort=None, json_schema=None):
        self.calls.append({"system": system, "user": messages[-1].content, "schema": json_schema})
        return Response(self.reply, [], Usage(input_tokens=1000, output_tokens=300), "end_turn")


GOOD_REPLY = json.dumps(
    {
        "one_line": "SCOPE flags wrong readbacks with a small LLM.",
        "problem": "Readback errors are missed.",
        "method": "Prompted LLM with examples.",
        "data": "Not stated.",
        "results": "91.05% accuracy.",
        "limitations": "Simulated traffic only.",
        "relevance": "Directly applicable to ATC safety nets.",
        "key_terms": ["readback", "ATC", "LLM"],
        "tags": ["ATM", "Speech Recognition", "llm-agents"],
        "confidence": "Dataset size unclear.",
    }
)


def test_resolve_source_variants(tmp_path):
    assert resolve_source("https://arxiv.org/abs/2605.29543v2").arxiv_id == "2605.29543"
    assert resolve_source("2605.29543").kind == "arxiv"
    assert resolve_source("https://example.com/2605.29543.pdf").kind == "url"
    f = tmp_path / "2605.29543.txt"
    f.write_text("x")
    assert resolve_source(str(f)).kind == "file"
    with pytest.raises(ValueError):
        resolve_source("not a thing")
    with pytest.raises(ValueError):
        resolve_source("")


def test_arxiv_metadata_parses_feed():
    class Client:
        def get(self, url, params=None):
            assert params["id_list"] == "2605.29543"

            class R:
                status_code = 200
                content = ARXIV_XML

            return R()

    meta = arxiv_metadata("2605.29543", client=Client())
    assert meta.title.startswith("SCOPE: A Lightweight-training") and "  " not in meta.title
    assert meta.authors == ["A. Author", "B. Author"] and meta.published == "2026-05-28"
    assert meta.doi == "10.1000/xyz" and meta.categories == ["cs.CL", "eess.AS"] and meta.arxiv_id == "2605.29543"


def test_trim_and_budget():
    text = "A" * 1000 + "\n\n\n\n" + "B" * 1000
    out, trimmed = trim_text(text, 500)
    assert trimmed and out.startswith("A" * 350) and out.endswith("B" * 150) and "omitted" in out
    same, t2 = trim_text("short", 500)
    assert same == "short" and not t2
    assert text_budget(FakeProvider("", context_window=16384)) == int((16384 - 5500) * 3.2)
    assert text_budget(FakeProvider("", context_window=1_000_000)) == 300_000
    assert text_budget(FakeProvider("", context_window=4096)) == 12_000


def test_write_note_fields_schema_and_fallback():
    meta = PaperMeta(title="T", url="u", authors=["X"], published="2026-01-01", abstract="abs")
    provider = FakeProvider(GOOD_REPLY)
    fields, usage = write_note_fields("body text", meta, provider, memory_profile="ATM person")
    assert fields["results"] == "91.05% accuracy." and fields["tags"] == ["atm", "speech-recognition", "llm-agents"]
    assert usage.input_tokens == 1000
    call = provider.calls[0]
    assert call["schema"] is NOTE_SCHEMA and "ATM person" in call["system"]
    assert "Title: T" in call["user"] and "Abstract: abs" in call["user"] and "body text" in call["user"]
    bad = FakeProvider("<think>hmm</think>Sorry, here is prose about the paper.")
    fields2, _ = write_note_fields("body", meta, bad)
    assert fields2["problem"].startswith("Sorry") and "raw reply" in fields2["confidence"] and fields2["tags"] == []


def test_render_note_structure():
    meta = PaperMeta(title="My: Paper", url="https://arxiv.org/abs/1", authors=[f"A{i}" for i in range(8)], published="2026-02-02", arxiv_id="1")
    fields = json.loads(GOOD_REPLY)
    md = render_note(meta, fields, model="qwen3:8b", extra_tags=["reading-list"], trimmed=True, warnings=["abstract only"])
    assert md.startswith('---\ntitle: "My: Paper"\ntype: paper\n')
    assert "tags: [reading-list, ATM, Speech Recognition, llm-agents]" in md
    assert "# My: Paper" in md and "A0, A1, A2, A3, A4, A5 et al." in md
    for h in ("## Problem", "## Method", "## Data", "## Results", "## Limitations", "## Relevance to my work", "## Key terms", "## Confidence and gaps"):
        assert h in md
    assert "trimmed" in md and "- abstract only" in md and "**One line:** SCOPE flags" in md


def test_load_source_file_and_make_note(tmp_path):
    paper = tmp_path / "paper.md"
    paper.write_text("# A Local Paper\n\narXiv:2401.00001\n\n" + "Content paragraph. " * 50)
    ref = resolve_source(str(paper))
    meta, text, warnings = load_source(ref)
    assert meta.title == "A Local Paper" and meta.arxiv_id == "2401.00001" and "Content paragraph." in text and warnings == []

    provider = FakeProvider(GOOD_REPLY)
    stages = []
    res = make_paper_note(str(paper), tmp_path, provider, tags=["test"], index=False, on_progress=lambda s, m: stages.append(s))
    assert res.path.parent == tmp_path / "notes" / "papers" and res.path.name.endswith("-a-local-paper.md")
    body = res.path.read_text()
    assert "type: paper" in body and "tags: [test, atm, speech-recognition, llm-agents]" in body
    assert res.indexed is None and res.fields["one_line"].startswith("SCOPE") and stages[:2] == ["fetch", "fetch"]
    # a second note on the same day and title gets a distinct file name
    res2 = make_paper_note(str(paper), tmp_path, provider, index=False)
    assert res2.path != res.path and res2.path.name.endswith("-a-local-paper-2.md")


def test_make_note_with_failed_index_is_reported(tmp_path, monkeypatch):
    import agentkit.tasks.papernotes as pn

    monkeypatch.setattr(pn, "index_paths", lambda root, paths: [type("R", (), {"status": "error", "error": "no embedder", "n_chunks": 0})()])
    paper = tmp_path / "p.txt"
    paper.write_text("Title line\n\nbody")
    res = make_paper_note(str(paper), tmp_path, FakeProvider(GOOD_REPLY), index=True)
    assert res.indexed.status == "error" and any("not indexed" in w for w in res.warnings)
    # the note itself is written before indexing and stays clean: `agentkit notes index` can add it later
    assert res.path.exists() and "no embedder" not in res.path.read_text()
