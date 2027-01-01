import sqlite3

from agentkit.evals.triage_eval import feedback_cases, run_triage_eval
from agentkit.llm.base import Capabilities, Message, Response, Usage
from agentkit.watch.config import Topic
from agentkit.watch.feedback import Feedback, add_feedback, load_feedback, pick_examples, render_feedback, save_feedback
from agentkit.watch.items import Item
from agentkit.watch.pipeline import triage_details
from agentkit.watch.seen import SeenStore
from agentkit.watch.triage import Triaged, triage

TOPICS = [Topic(id="aviation-ai", name="Aviation AI"), Topic(id="atc-comms", name="Comms", parent="aviation-ai")]


class FakeProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self, reply_for_batch):
        self.reply_for_batch = reply_for_batch
        self.systems: list[str] = []
        self.capabilities = Capabilities(native_tools=True, context_window=16384)

    def complete(self, *, system, messages, tools=None, max_tokens=None, effort=None, json_schema=None):
        self.systems.append(system)
        import re

        titles = re.findall(r"^\[\d+\] (.+?) — ", messages[-1].content, flags=re.MULTILINE)
        return Response(text=self.reply_for_batch(titles), tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn")


def items(n):
    return [Item(title=f"Paper {i}", url=f"https://x.example/{i}", source="arxiv", summary=f"about {i}", published="2026-12-30") for i in range(1, n + 1)]


# ------------------------------------------------------------ seen store details


def test_seen_store_records_digest_positions_and_migrates_old_databases(tmp_path):
    db = tmp_path / "agentkit.sqlite"
    old = sqlite3.connect(db)  # a database from before the extra columns existed
    old.executescript(
        "CREATE TABLE seen (key TEXT PRIMARY KEY, title TEXT NOT NULL, url TEXT NOT NULL, source TEXT NOT NULL, topic TEXT NOT NULL DEFAULT '', "
        "score INTEGER, first_seen TEXT NOT NULL, digest TEXT NOT NULL DEFAULT '');"
        "INSERT INTO seen VALUES ('k0', 'Old', 'https://old', 'rss', '', 8, '2026-12-01T00:00:00+00:00', '2026-12-01.md');"
    )
    old.close()
    store = SeenStore(db)
    assert store.digest_items("2026-12-01.md")[0]["rank"] == 0  # migrated row, no position

    its = items(4)
    kept = [Triaged(item=its[1], score=9, topic="atc-comms", why="speech"), Triaged(item=its[0], score=8, topic="aviation-ai")]
    overflow = [Triaged(item=its[2], score=7)]
    scored = kept + overflow + [Triaged(item=its[3], score=3)]
    details = triage_details(kept, overflow, scored, min_score=7)
    assert details[its[1].key()] == {"score": 9, "topic": "atc-comms", "why": "speech", "rank": 1, "status": "kept"}
    assert details[its[2].key()]["status"] == "overflow" and details[its[3].key()]["status"] == "dropped"
    store.mark(its, digest="2027-01-01.md", details=details)
    rows = store.digest_items("2027-01-01.md")
    assert [(r["rank"], r["title"], r["status"]) for r in rows] == [(1, "Paper 2", "kept"), (2, "Paper 1", "kept"), (0, "Paper 3", "overflow"), (0, "Paper 4", "dropped")]
    assert rows[0]["why"] == "speech" and rows[0]["summary"] == "about 2" and rows[0]["published"] == "2026-12-30"
    assert store.latest_digest() == "2027-01-01.md"
    # the old call shape still works
    store.mark([Item(title="Five", url="https://x.example/5", source="rss")], digest="2027-01-02.md", scores={"https://x.example/5": 6})
    assert store.latest_digest() == "2027-01-02.md"
    store.close()


# ---------------------------------------------------------------- feedback file


def test_feedback_roundtrip_merge_and_examples(tmp_path):
    assert load_feedback(tmp_path) == []
    a = Feedback(title="PhotoBomb3D", url="https://hn/1", verdict="bad", date="2027-01-01", source="Hacker News", model_score=8, note="not about agents")
    b = Feedback(title="Readback LLM", url="https://arxiv/2", verdict="good", date="2027-01-01", source="arXiv", model_score=6, topic="atc-comms", summary="ATC speech")
    path = save_feedback(tmp_path, [a, b])
    assert path == tmp_path / "memory" / "triage-feedback.yaml" and path.read_text().startswith("# Your verdicts")
    assert load_feedback(tmp_path) == [a, b]
    # a new verdict on the same item replaces the old one; unknown verdicts are ignored on load
    merged = add_feedback(tmp_path, [Feedback(title="PhotoBomb3D", url="https://hn/1", verdict="good", date="2027-01-02")])
    assert [e.verdict for e in merged] == ["good", "good"] and len(load_feedback(tmp_path)) == 2
    path.write_text(path.read_text() + "- title: junk\n  url: u\n  verdict: maybe\n")
    assert len(load_feedback(tmp_path)) == 2

    text = render_feedback([a, b], min_score=7)
    assert text.startswith("Past verdicts from the user")
    assert '"PhotoBomb3D" (Hacker News, model gave 8) → NOT relevant, score 4 or lower. not about agents' in text
    assert '"Readback LLM" (arXiv, model gave 6) → relevant, score 7 or higher; topic atc-comms' in text
    assert render_feedback([]) == ""

    many = [Feedback(title=f"g{i}", url=f"g{i}", verdict="good", date=f"2027-01-{i:02d}") for i in range(1, 10)]
    many += [Feedback(title=f"b{i}", url=f"b{i}", verdict="bad", date=f"2027-01-{i:02d}") for i in range(1, 4)]
    picked = pick_examples(many, limit=6)
    assert [e.title for e in picked] == ["b3", "g9", "b2", "g8", "b1", "g7"]


def test_triage_prompt_includes_feedback_block():
    prov = FakeProvider(lambda titles: '{"ratings": [' + ",".join(f'{{"n": {i}, "score": 8, "topic": "atc-comms", "why": "w"}}' for i in range(1, len(titles) + 1)) + "]}")
    fb = [Feedback(title="PhotoBomb3D", url="https://hn/1", verdict="bad", date="2027-01-01")]
    out, _ = triage(items(2), TOPICS, "", prov, feedback=fb, min_score=7)
    assert len(out) == 2 and "Past verdicts" in prov.systems[0] and "PhotoBomb3D" in prov.systems[0]
    triage(items(1), TOPICS, "", prov)
    assert "Past verdicts" not in prov.systems[1]


# -------------------------------------------------------------- eval integration


def test_feedback_cases_and_leave_batch_out():
    fb = [
        Feedback(title="Paper 1", url="https://x.example/1", verdict="bad", date="2027-01-01", source="arxiv"),
        Feedback(title="Paper 2", url="https://x.example/2", verdict="good", date="2027-01-01", source="arxiv", topic="atc-comms"),
        Feedback(title="Other", url="https://x.example/9", verdict="good", date="2027-01-01"),
    ]
    cases = feedback_cases(fb, min_score=7)
    assert [(c.expect, c.expect_topic, c.origin) for c in cases] == [((0, 6), None, "feedback"), ((7, 10), "atc-comms", "feedback"), ((7, 10), None, "feedback")]

    def reply(titles):  # the model agrees Paper 1 is noise, rates the rest high, but never picks a sub-topic
        return '{"ratings": [' + ",".join(f'{{"n": {i}, "score": {3 if t == "Paper 1" else 9}, "topic": "aviation-ai", "why": "w"}}' for i, t in enumerate(titles, start=1)) + "]}"

    prov = FakeProvider(reply)
    results, usage, _ = run_triage_eval(cases, TOPICS, "", prov, batch_size=2, feedback=fb, min_score=7)
    # batch 1 held Paper 1 and Paper 2, so only "Other" could serve as an example there; batch 2 the reverse
    assert "Paper 1" not in prov.systems[0] and "Paper 2" not in prov.systems[0] and "Other" in prov.systems[0]
    assert "Other" not in prov.systems[1] and "Paper 1" in prov.systems[1]
    assert [r.passed for r in results] == [True, False, True]  # Paper 2 scored 9 but with the wrong topic
    assert results[1].topic_pass is False and results[0].topic_pass is None
    assert usage.input_tokens == 20
