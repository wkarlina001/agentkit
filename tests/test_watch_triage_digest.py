from pathlib import Path

from agentkit.llm.base import Capabilities, Message, Response, Usage
from agentkit.watch.config import Topic
from agentkit.watch.digest import digest_path, parse_themes, render_digest, synthesize_themes
from agentkit.watch.items import Item
from agentkit.watch.sources import SourceReport
from agentkit.watch.config import SourceSpec
from agentkit.watch.triage import Triaged, extract_json, parse_triage, triage


class FakeProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.capabilities = Capabilities(native_tools=True, context_window=16384)

    def complete(self, *, system: str, messages: list[Message], tools=None, max_tokens=None, effort=None, json_schema=None):
        self.calls.append({"system": system, "user": messages[-1].content, "effort": effort, "schema": json_schema})
        return Response(text=self.replies.pop(0), tool_calls=[], usage=Usage(input_tokens=100, output_tokens=20), stop_reason="end_turn")


TOPICS = [Topic(id="agentic-ai", name="Agents", description="agent harnesses"), Topic(id="aviation-ai", name="Aviation AI")]


def make_items(n: int) -> list[Item]:
    return [Item(title=f"Paper {i}", url=f"https://x.example/{i}", source="arxiv", summary=f"About thing {i}", published="2026-12-30") for i in range(1, n + 1)]


def test_extract_json_handles_fences_prose_and_trailing_commas():
    assert extract_json('Sure:\n```json\n[{"n": 1, "score": 7,}]\n```') == [{"n": 1, "score": 7}]
    assert extract_json('text {"a": 1} more') == {"a": 1}
    assert extract_json("no json here") is None


def test_parse_triage_clamps_and_validates():
    out = parse_triage('[{"n": 1, "score": 12, "topic": "agentic-ai", "why": "x"}, {"n": 2, "score": "bad"}, {"n": 9, "score": 5}, {"score": 3}]', 3, {"agentic-ai"})
    assert out[1] == {"score": 10, "topic": "agentic-ai", "why": "x"}
    assert out[2]["score"] is None
    assert 9 not in out and 4 not in out  # out of range / position past n_items


def test_triage_batches_and_passes_effort():
    items = make_items(3)
    provider = FakeProvider(
        [
            '{"ratings": [{"n":1,"score":8,"topic":"aviation-ai","why":"ATC"},{"n":2,"score":2,"topic":"none","why":"off"}]}',
            '```json\n[{"n":1,"score":6,"topic":"agentic-ai","why":"harness"}]\n```',
        ]
    )
    scored, usage = triage(items, TOPICS, "profile text", provider, batch_size=2, effort="none")
    assert [t.score for t in scored] == [8, 2, 6]
    assert scored[0].topic == "aviation-ai" and scored[1].topic == "" and scored[2].why == "harness"
    assert usage.input_tokens == 200
    assert all(c["effort"] == "none" for c in provider.calls)
    assert all(c["schema"]["required"] == ["ratings"] for c in provider.calls)
    assert "profile text" in provider.calls[0]["system"] and "[2] Paper 2" in provider.calls[0]["user"]


def test_triage_splits_unparseable_batch_once():
    items = make_items(4)
    provider = FakeProvider(["garbage", "still garbage", '[{"n":1,"score":9},{"n":2,"score":1}]'])
    scored, _ = triage(items, TOPICS, "", provider, batch_size=4)
    assert len(provider.calls) == 3  # whole batch, then two halves
    assert [t.score for t in scored] == [None, None, 9, 1]


def test_parse_themes_validates_items_and_citations():
    text = '{"themes": [{"title": "Speech", "summary": "Readback detection improves [1][9].", "so_what": "Useful.", "items": [1, 9]},' \
           '{"title": "Dup", "summary": "Same item again [1].", "items": [1]}, {"title": "Empty", "summary": "No cites.", "items": []}]}'
    themes = parse_themes(text, 3)
    assert len(themes) == 1
    assert themes[0].items == [1] and themes[0].summary == "Readback detection improves [1]."


def test_synthesize_and_render(tmp_path: Path):
    kept = [Triaged(item=it, score=8 - i, topic="aviation-ai", why=f"why {i}") for i, it in enumerate(make_items(3))]
    provider = FakeProvider(['{"themes": [{"title": "T1", "summary": "A [1][2].", "so_what": "S.", "items": [1, 2]}]}'])
    themes, usage, err = synthesize_themes(kept, TOPICS, "", provider)
    assert err is None and len(themes) == 1 and usage.output_tokens == 20
    reports = [SourceReport(spec=SourceSpec(kind="rss", name="Feed", url="https://f"), count=5, seconds=0.5),
               SourceReport(spec=SourceSpec(kind="hn", name="HN", query="x"), error="HTTP 500")]
    md = render_digest(date="2026-12-31", since="2026-12-24", kept=kept, themes=themes, reports=reports,
                       stats={"collected": 10, "sources_ok": 1, "new": 3, "untriaged": 0}, model="fake-1", min_score=6)
    assert "# Field digest — 2026-12-31" in md and "### 1. T1" in md and "**So what:** S." in md
    assert "## Also new" in md and "[Paper 3](https://x.example/3)" in md
    assert "- HN: failed (HTTP 500)" in md and "- Feed: 5 items" in md

    p1 = digest_path(tmp_path, "2026-12-31")
    p1.write_text("x")
    p2 = digest_path(tmp_path, "2026-12-31")
    assert p1.name == "2026-12-31.md" and p2.name == "2026-12-31-2.md"


def test_render_without_themes_lists_items_and_synth_error():
    kept = [Triaged(item=make_items(1)[0], score=None)]
    md = render_digest(date="d", since="s", kept=kept, themes=[], reports=[], stats={"collected": 1, "sources_ok": 1, "new": 1, "untriaged": 1},
                       model="m", min_score=6, synth_error="model down")
    assert "_Themes unavailable: model down_" in md and "## New items" in md and "no usable triage score" in md


def test_render_topics_hierarchy_and_parse_accepts_subtopics():
    from agentkit.watch.triage import render_topics

    topics = [
        Topic(id="aviation-ai", name="Aviation AI", description="AI in ATM"),
        Topic(id="atc-comms", name="Controller-pilot communication", description="speech, readback", parent="aviation-ai"),
        Topic(id="agentic-ai", name="Agents"),
    ]
    text = render_topics(topics)
    assert text.index("- aviation-ai:") < text.index("    - atc-comms:") < text.index("- agentic-ai:")
    assert "most specific sub-topic id" in text
    assert "sub-topic" not in render_topics([Topic(id="a", name="A")])
    out = parse_triage('[{"n": 1, "score": 9, "topic": "atc-comms", "why": "x"}]', 1, {t.id for t in topics})
    assert out[1]["topic"] == "atc-comms"


def test_render_digest_groups_by_topic_and_subtopic():
    from agentkit.watch.digest import Theme

    topics = [
        Topic(id="aviation-ai", name="Aviation AI"),
        Topic(id="atc-comms", name="Controller-pilot communication", parent="aviation-ai"),
        Topic(id="trajectory-cdr", name="Trajectory and conflict", parent="aviation-ai"),
        Topic(id="agentic-ai", name="Agents"),
    ]
    items = make_items(5)
    kept = [
        Triaged(item=items[0], score=9, topic="atc-comms", why="w1"),
        Triaged(item=items[1], score=8, topic="trajectory-cdr"),
        Triaged(item=items[2], score=8, topic="aviation-ai"),
        Triaged(item=items[3], score=7, topic="agentic-ai"),
        Triaged(item=items[4], score=7, topic=""),
    ]
    themes = [Theme(title="T", summary="S [1][4].", so_what="", items=[1, 4])]
    stats = {"collected": 5, "sources_ok": 1, "new": 5, "untriaged": 0}
    md = render_digest(date="d", since="s", kept=kept, themes=themes, reports=[], stats=stats, model="m", min_score=7, topics=topics)
    assert "## By topic" in md and "## Also new" not in md
    order = ["### Aviation AI (3)", "#### Controller-pilot communication", "#### Trajectory and conflict", "#### General", "### Agents (1)", "### Unsorted (1)"]
    positions = [md.index(h) for h in order]
    assert positions == sorted(positions)
    assert md.count("[Paper 1](https://x.example/1)") == 1  # listed once; the theme only cites its number
    assert "_Items: [1] Paper 1, [4] Paper 4_" in md and "w1" in md
    # the old layout is unchanged when no topic list is given
    legacy = render_digest(date="d", since="s", kept=kept, themes=themes, reports=[], stats=stats, model="m", min_score=7)
    assert "## Also new" in legacy and "## By topic" not in legacy
