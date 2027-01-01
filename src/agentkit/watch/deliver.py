"""Deliver a written digest: macOS notification, chat webhook (Slack, Teams, Discord) or email.

Configured under `deliver:` in config/sources.yaml. Anything personal (addresses, webhook URLs,
passwords) is read from environment variables named in the config, so the YAML can stay public
and the values live in .env.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import smtplib
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import httpx

KINDS = ("notify", "webhook", "email")
FORMATS = ("slack", "teams", "discord", "text")


@dataclass
class DeliverySpec:
    kind: str
    name: str = ""
    enabled: bool = True
    full: bool = False  # webhook: post the whole digest instead of the summary
    # webhook
    url: str = ""
    url_env: str = "AGENTKIT_WEBHOOK_URL"
    format: str = "slack"
    # email
    to: str = ""
    to_env: str = "AGENTKIT_DIGEST_TO"
    sender: str = ""
    sender_env: str = "AGENTKIT_DIGEST_FROM"
    smtp_host: str = ""
    smtp_host_env: str = "AGENTKIT_SMTP_HOST"
    smtp_port: int = 587
    smtp_user_env: str = "AGENTKIT_SMTP_USER"
    smtp_password_env: str = "AGENTKIT_SMTP_PASSWORD"
    starttls: bool = True

    def label(self) -> str:
        return self.name or self.kind

    def value(self, attr: str) -> str:
        """A literal setting, else the environment variable named for it."""
        literal = getattr(self, attr, "") or ""
        if literal:
            return str(literal)
        env_name = getattr(self, f"{attr}_env", "") or ""
        return os.environ.get(env_name, "") if env_name else ""

    def missing(self) -> list[str]:
        """Settings this delivery needs and does not have (as environment variable names)."""
        need = {"webhook": ["url"], "email": ["to", "smtp_host"]}.get(self.kind, [])
        return [getattr(self, f"{a}_env") for a in need if not self.value(a)]


@dataclass
class DeliveryReport:
    kind: str
    label: str
    ok: bool
    detail: str = ""


@dataclass
class DigestSummary:
    title: str
    stats: str
    themes: list[tuple[str, str]] = field(default_factory=list)  # (title, so what)
    topics: list[tuple[str, int]] = field(default_factory=list)  # (name, items)
    kept: int = 0
    date: str = ""


# ------------------------------------------------------------------- summary


def summarize_digest(markdown: str) -> DigestSummary:
    """Pull title, stats line, themes and per-topic counts out of a rendered digest."""
    lines = markdown.splitlines()
    title = next((ln[2:].strip() for ln in lines if ln.startswith("# ")), "Field digest")
    stats = ""
    for ln in lines[1:]:
        if ln.strip() and not ln.startswith("#"):
            stats = ln.strip()
            break
    # the stats line may wrap in a terminal paste but is one line in the file
    m = re.search(r"(\d+) kept", stats)
    kept = int(m.group(1)) if m else 0
    m = re.search(r"(\d{4}-\d{2}-\d{2})", title)
    date = m.group(1) if m else ""
    themes: list[tuple[str, str]] = []
    topics: list[tuple[str, int]] = []
    section = ""
    current: str | None = None
    for ln in lines:
        if ln.startswith("## "):
            section = ln[3:].strip().lower()
            current = None
            continue
        if section == "themes" and ln.startswith("### "):
            current = re.sub(r"^\d+\.\s*", "", ln[4:].strip())
            themes.append((current, ""))
        elif section == "themes" and current and ln.startswith("**So what:**"):
            themes[-1] = (current, ln[len("**So what:**") :].strip())
        elif section == "by topic" and ln.startswith("### "):
            mt = re.match(r"(.+?)\s*\((\d+)\)\s*$", ln[4:].strip())
            if mt:
                topics.append((mt.group(1), int(mt.group(2))))
    return DigestSummary(title=title, stats=stats, themes=themes, topics=topics, kept=kept, date=date)


def summary_text(s: DigestSummary, path: Path | None = None, *, fmt: str = "text") -> str:
    b = "*" if fmt == "slack" else "**"
    out = [f"{b}{s.title}{b}"]
    if s.stats:
        out.append(s.stats)
    if s.themes:
        out.append("")
        for i, (title, so_what) in enumerate(s.themes, start=1):
            out.append(f"{i}. {b}{title}{b}" + (f" — {so_what}" if so_what else ""))
    if s.topics:
        out.append("")
        out.append("By topic: " + ", ".join(f"{name} ({n})" for name, n in s.topics))
    if path is not None:
        out.append("")
        out.append(f"Full digest: {path}")
    return "\n".join(out)


def notification_text(s: DigestSummary) -> tuple[str, str]:
    title = f"agentkit digest {s.date}".strip()
    body = f"{s.kept} items kept, {len(s.themes)} themes" if s.kept else "nothing new passed triage"
    if s.themes:
        body += ": " + "; ".join(t for t, _ in s.themes[:3])
    return title, body[:200]


# ------------------------------------------------------------------- payloads


def webhook_payload(fmt: str, text: str, title: str) -> tuple[dict[str, Any] | str, dict[str, str]]:
    """(body, headers) for one chat platform. Returns a str body for plain-text endpoints."""
    if fmt == "teams":
        card = {
            "type": "AdaptiveCard",
            "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
            "version": "1.4",
            "body": [{"type": "TextBlock", "text": text, "wrap": True}],
        }
        body = {"type": "message", "attachments": [{"contentType": "application/vnd.microsoft.card.adaptive", "content": card}]}
        return body, {"Content-Type": "application/json"}
    if fmt == "discord":
        return {"content": text[:1990]}, {"Content-Type": "application/json"}
    if fmt == "text":
        return text, {"Content-Type": "text/plain; charset=utf-8", "Title": title[:200]}
    return {"text": text}, {"Content-Type": "application/json"}  # slack and compatible


def build_email(*, to: str, sender: str, subject: str, body: str) -> EmailMessage:
    msg = EmailMessage()
    msg["To"] = to
    msg["From"] = sender or to
    msg["Subject"] = subject
    msg.set_content(body)
    return msg


def _escape_applescript(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


# -------------------------------------------------------------------- senders


def post_http(url: str, body: dict[str, Any] | str, headers: dict[str, str]) -> str:
    with httpx.Client(timeout=30) as client:
        r = client.post(url, json=body, headers=headers) if isinstance(body, dict) else client.post(url, content=body.encode(), headers=headers)
        r.raise_for_status()
        return f"HTTP {r.status_code}"


def send_smtp(spec: DeliverySpec, msg: EmailMessage) -> str:
    host = spec.value("smtp_host")
    user = os.environ.get(spec.smtp_user_env, "")
    password = os.environ.get(spec.smtp_password_env, "")
    with smtplib.SMTP(host, spec.smtp_port, timeout=30) as smtp:
        if spec.starttls:
            smtp.starttls()
        if user:
            smtp.login(user, password)
        smtp.send_message(msg)
    return f"sent to {msg['To']} via {host}"


def system_notify(title: str, body: str) -> str:
    system = platform.system()
    if system == "Darwin":
        script = f'display notification "{_escape_applescript(body)}" with title "{_escape_applescript(title)}"'
        subprocess.run(["osascript", "-e", script], check=True, capture_output=True, timeout=10)
        return "macOS notification"
    if shutil.which("notify-send"):
        subprocess.run(["notify-send", title, body], check=True, capture_output=True, timeout=10)
        return "desktop notification"
    raise RuntimeError(f"no notifier on {system}")


# ------------------------------------------------------------------- deliver


def deliver(
    specs: list[DeliverySpec],
    *,
    markdown: str,
    path: Path | None,
    post: Callable[[str, dict[str, Any] | str, dict[str, str]], str] = post_http,
    send: Callable[[DeliverySpec, EmailMessage], str] = send_smtp,
    notify: Callable[[str, str], str] = system_notify,
    only: str | None = None,
) -> list[DeliveryReport]:
    """Send the digest everywhere configured. One failure never stops the others."""
    summary = summarize_digest(markdown)
    reports: list[DeliveryReport] = []
    for spec in specs:
        if not spec.enabled or (only and spec.kind != only and spec.label() != only):
            continue
        missing = spec.missing()
        if missing:
            reports.append(DeliveryReport(spec.kind, spec.label(), False, "not configured: set " + ", ".join(missing)))
            continue
        try:
            if spec.kind == "notify":
                title, body = notification_text(summary)
                detail = notify(title, body)
            elif spec.kind == "webhook":
                text = markdown if spec.full else summary_text(summary, path, fmt=spec.format)
                body, headers = webhook_payload(spec.format, text, summary.title)
                detail = post(spec.value("url"), body, headers)
            elif spec.kind == "email":
                subject = f"{summary.title} · {summary.kept} kept" if summary.kept else summary.title
                msg = build_email(to=spec.value("to"), sender=spec.value("sender"), subject=subject, body=markdown)
                detail = send(spec, msg)
            else:
                raise ValueError(f"unknown delivery kind '{spec.kind}'")
            reports.append(DeliveryReport(spec.kind, spec.label(), True, detail))
        except Exception as e:  # noqa: BLE001 - report, keep delivering
            reports.append(DeliveryReport(spec.kind, spec.label(), False, f"{type(e).__name__}: {str(e)[:200]}"))
    return reports
