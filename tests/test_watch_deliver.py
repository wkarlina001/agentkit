from pathlib import Path

import pytest

from agentkit.config import ConfigError
from agentkit.watch.config import parse_watch_config
from agentkit.watch.deliver import (
    DeliverySpec,
    build_email,
    deliver,
    notification_text,
    summarize_digest,
    summary_text,
    webhook_payload,
)

DIGEST = """# Field digest — 2027-01-01

Window 2026-12-29 to 2027-01-01 · 171 items from 28 sources · 104 new · 25 kept (score ≥ 7) · model qwen3:8b

## Themes

### 1. Harness Design & Efficiency

Blah [1] [2].

**So what:** Scalability matters.

_Items: [1] A, [2] B_

### 2. Agent Evaluation & Safety

More [3].

## By topic

### Agentic AI and harness engineering (22)

#### Agent loops, harnesses and orchestration

- **[4] [Timetable](https://arxiv.org/abs/1)** — arXiv · score 9

### AI in aviation and air traffic management (3)

- **[6] [ADS-B](https://x)** — FlightGlobal · score 9

## Sources

- arXiv agents: 80 items
"""


def test_summarize_digest_reads_title_stats_themes_and_topics():
    s = summarize_digest(DIGEST)
    assert s.title == "Field digest — 2027-01-01" and s.date == "2027-01-01" and s.kept == 25
    assert s.stats.startswith("Window 2026-12-29")
    assert s.themes == [("Harness Design & Efficiency", "Scalability matters."), ("Agent Evaluation & Safety", "")]
    assert s.topics == [("Agentic AI and harness engineering", 22), ("AI in aviation and air traffic management", 3)]
    text = summary_text(s, Path("digests/2027-01-01.md"), fmt="slack")
    assert text.startswith("*Field digest — 2027-01-01*") and "1. *Harness Design & Efficiency* — Scalability matters." in text
    assert "By topic: Agentic AI and harness engineering (22), AI in aviation and air traffic management (3)" in text
    assert text.endswith("Full digest: digests/2027-01-01.md")
    assert "**Harness" in summary_text(s, fmt="teams")
    title, body = notification_text(s)
    assert title == "agentkit digest 2027-01-01" and body.startswith("25 items kept, 2 themes: Harness Design")


def test_summarize_empty_digest():
    s = summarize_digest("# Field digest — 2027-01-02\n\nWindow a to b · 0 kept (score ≥ 7)\n\nNothing new passed triage this week.\n")
    assert s.kept == 0 and s.themes == [] and notification_text(s)[1] == "nothing new passed triage"


def test_webhook_payloads_per_platform():
    body, headers = webhook_payload("slack", "hi", "t")
    assert body == {"text": "hi"} and headers["Content-Type"] == "application/json"
    body, _ = webhook_payload("teams", "hi", "t")
    assert body["attachments"][0]["content"]["body"][0]["text"] == "hi"
    body, _ = webhook_payload("discord", "x" * 3000, "t")
    assert len(body["content"]) == 1990
    body, headers = webhook_payload("text", "hi", "title")
    assert body == "hi" and headers["Title"] == "title"


def test_build_email_defaults_sender_to_recipient():
    msg = build_email(to="a@example.com", sender="", subject="s", body="b")
    assert msg["From"] == "a@example.com" and msg["To"] == "a@example.com" and msg.get_content().strip() == "b"


def test_spec_values_come_from_env_and_missing_is_reported(monkeypatch):
    spec = DeliverySpec(kind="webhook")
    monkeypatch.delenv("AGENTKIT_WEBHOOK_URL", raising=False)
    assert spec.value("url") == "" and spec.missing() == ["AGENTKIT_WEBHOOK_URL"]
    monkeypatch.setenv("AGENTKIT_WEBHOOK_URL", "https://hook")
    assert spec.value("url") == "https://hook" and spec.missing() == []
    assert DeliverySpec(kind="webhook", url="https://literal").value("url") == "https://literal"
    mail = DeliverySpec(kind="email")
    monkeypatch.delenv("AGENTKIT_DIGEST_TO", raising=False)
    monkeypatch.delenv("AGENTKIT_SMTP_HOST", raising=False)
    assert mail.missing() == ["AGENTKIT_DIGEST_TO", "AGENTKIT_SMTP_HOST"]
    assert DeliverySpec(kind="notify").missing() == []


def test_deliver_uses_injected_senders_and_isolates_failures(monkeypatch):
    monkeypatch.setenv("AGENTKIT_WEBHOOK_URL", "https://hook")
    monkeypatch.setenv("AGENTKIT_DIGEST_TO", "me@example.com")
    monkeypatch.setenv("AGENTKIT_SMTP_HOST", "smtp.example.com")
    posted, mailed, notified = [], [], []

    def post(url, body, headers):
        posted.append((url, body))
        return "HTTP 200"

    def send(spec, msg):
        mailed.append((spec.value("to"), msg["Subject"], msg.get_content()))
        return "sent"

    def notify(title, body):
        notified.append((title, body))
        raise RuntimeError("no notifier")

    specs = [
        DeliverySpec(kind="notify"),
        DeliverySpec(kind="webhook", format="teams", name="teams-channel"),
        DeliverySpec(kind="webhook", format="slack", full=True, enabled=False),
        DeliverySpec(kind="email"),
        DeliverySpec(kind="webhook", url_env="UNSET_HOOK_URL", name="second-hook"),
    ]
    reports = deliver(specs, markdown=DIGEST, path=Path("digests/2027-01-01.md"), post=post, send=send, notify=notify)
    assert [(r.label, r.ok) for r in reports] == [("notify", False), ("teams-channel", True), ("email", True), ("second-hook", False)]
    assert "RuntimeError: no notifier" in reports[0].detail and "set UNSET_HOOK_URL" in reports[3].detail
    assert posted[0][0] == "https://hook" and "Full digest: digests/2027-01-01.md" in posted[0][1]["attachments"][0]["content"]["body"][0]["text"]
    assert mailed[0][0] == "me@example.com" and mailed[0][1] == "Field digest — 2027-01-01 · 25 kept" and "## Themes" in mailed[0][2]
    # --only picks one delivery by kind or name
    only = deliver(specs, markdown=DIGEST, path=None, post=post, send=send, notify=notify, only="email")
    assert [r.label for r in only] == ["email"]


def test_parse_watch_config_deliveries():
    raw = {"topics": [{"id": "a", "name": "A"}], "sources": [], "deliver": [{"kind": "notify"}, {"kind": "webhook", "format": "teams", "url_env": "HOOK"}]}
    cfg = parse_watch_config(raw)
    assert [d.kind for d in cfg.deliveries] == ["notify", "webhook"] and cfg.deliveries[1].url_env == "HOOK"
    with pytest.raises(ConfigError):
        parse_watch_config({"topics": [], "sources": [], "deliver": [{"kind": "pigeon"}]})
    with pytest.raises(ConfigError):
        parse_watch_config({"topics": [], "sources": [], "deliver": [{"kind": "webhook", "format": "fax"}]})
