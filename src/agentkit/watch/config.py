"""Loader for config/sources.yaml: topics to watch and the sources to collect from."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from ..config import ConfigError, expand_env
from .deliver import FORMATS, KINDS as DELIVERY_KINDS, DeliverySpec

KINDS = ("arxiv", "semantic_scholar", "openalex", "rss", "hn", "github")


@dataclass
class Topic:
    id: str
    name: str
    description: str = ""
    parent: str | None = None  # id of a top-level topic; a sub-topic inherits its parent's sources


@dataclass
class SourceSpec:
    kind: str
    topic: str = ""
    name: str = ""
    query: str = ""
    url: str = ""
    categories: list[str] = field(default_factory=list)
    max: int = 30
    enabled: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def label(self) -> str:
        return self.name or f"{self.kind}: {self.query or self.url}"


# Research briefs: pages from these hosts are read first (publishers, authorities, primary
# sources) and these last (mirrors that block bots or copy others' work). Host suffix match.
# Override both lists under `research:` in config/sources.yaml.
DEFAULT_PREFER_DOMAINS = [
    "arxiv.org", "doi.org", "ieeexplore.ieee.org", "dl.acm.org", "sciencedirect.com", "springer.com",
    "nature.com", "mdpi.com", "wiley.com", "tandfonline.com", "aiaa.org", "eurocontrol.int", "sesarju.eu",
    "faa.gov", "easa.europa.eu", "icao.int", "skybrary.aero", "nasa.gov", "github.com", "docs.python.org",
]
DEFAULT_DEMOTE_DOMAINS = [
    "researchgate.net", "academia.edu", "grokipedia.com", "scribd.com", "studocu.com", "coursehero.com",
    "pinterest.com", "quora.com",
]


@dataclass
class WatchConfig:
    lookback_days: int = 7
    min_score: int = 6
    batch_size: int = 10
    max_items: int = 25
    triage_profile: str | None = None
    triage_effort: str | None = "none"
    synth_effort: str | None = None
    digest_dir: str = "digests"
    topics: list[Topic] = field(default_factory=list)
    sources: list[SourceSpec] = field(default_factory=list)
    deliveries: list[DeliverySpec] = field(default_factory=list)
    prefer_domains: list[str] = field(default_factory=lambda: list(DEFAULT_PREFER_DOMAINS))
    demote_domains: list[str] = field(default_factory=lambda: list(DEFAULT_DEMOTE_DOMAINS))

    def topic_ids(self) -> list[str]:
        return [t.id for t in self.topics]

    def topic(self, topic_id: str) -> Topic | None:
        return next((t for t in self.topics if t.id == topic_id), None)

    def top_topics(self) -> list[Topic]:
        return [t for t in self.topics if not t.parent]

    def subtopics(self, parent_id: str) -> list[Topic]:
        return [t for t in self.topics if t.parent == parent_id]

    def enabled_sources(self) -> list[SourceSpec]:
        return [s for s in self.sources if s.enabled]


def _pick(raw: dict[str, Any], cls: type) -> dict[str, Any]:
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in raw.items() if k in names}


def parse_watch_config(raw: dict[str, Any]) -> WatchConfig:
    topics = [Topic(**_pick(t, Topic)) for t in raw.get("topics") or []]
    for t in topics:
        if not t.id or not t.name:
            raise ConfigError("every topic needs 'id' and 'name'")
    ids = {t.id for t in topics}
    if len(ids) != len(topics):
        raise ConfigError("topic ids must be unique")
    by_id = {t.id: t for t in topics}
    for t in topics:
        if t.parent:
            if t.parent == t.id or t.parent not in by_id:
                raise ConfigError(f"topic '{t.id}' names unknown parent '{t.parent}'")
            if by_id[t.parent].parent:
                raise ConfigError(f"topic '{t.id}': parent '{t.parent}' is itself a sub-topic; only one level of sub-topics is supported")

    sources: list[SourceSpec] = []
    for i, s in enumerate(raw.get("sources") or []):
        if not isinstance(s, dict) or "kind" not in s:
            raise ConfigError(f"source #{i + 1} needs a 'kind' ({', '.join(KINDS)})")
        if s["kind"] not in KINDS:
            raise ConfigError(f"source #{i + 1}: unknown kind '{s['kind']}' (known: {', '.join(KINDS)})")
        known = _pick(s, SourceSpec)
        known["extra"] = {k: v for k, v in s.items() if k not in known}
        spec = SourceSpec(**known)
        if spec.kind == "rss" and not spec.url:
            raise ConfigError(f"rss source '{spec.label()}' needs a url")
        if spec.kind != "rss" and not spec.query:
            raise ConfigError(f"{spec.kind} source '{spec.label()}' needs a query")
        if spec.topic and spec.topic not in ids:
            raise ConfigError(f"source '{spec.label()}' names unknown topic '{spec.topic}'")
        sources.append(spec)

    deliveries: list[DeliverySpec] = []
    for i, d in enumerate(raw.get("deliver") or []):
        if not isinstance(d, dict) or d.get("kind") not in DELIVERY_KINDS:
            raise ConfigError(f"deliver #{i + 1} needs a 'kind' ({', '.join(DELIVERY_KINDS)})")
        spec = DeliverySpec(**_pick(d, DeliverySpec))
        if spec.kind == "webhook" and spec.format not in FORMATS:
            raise ConfigError(f"deliver '{spec.label()}': unknown format '{spec.format}' (known: {', '.join(FORMATS)})")
        deliveries.append(spec)

    research = raw.get("research") or {}
    if not isinstance(research, dict):
        raise ConfigError("research: must be a mapping (prefer_domains, demote_domains)")

    top = {k: v for k, v in raw.items() if k not in ("topics", "sources", "deliver", "research")}
    cfg = WatchConfig(**_pick(top, WatchConfig), topics=topics, sources=sources, deliveries=deliveries)
    if cfg.triage_effort in ("", "null"):
        cfg.triage_effort = None
    for key in ("prefer_domains", "demote_domains"):
        if key in research:
            setattr(cfg, key, [str(d).strip().lower() for d in (research[key] or []) if str(d).strip()])
    return cfg


def load_watch_config(root: Path) -> WatchConfig:
    path = root / "config" / "sources.yaml"
    if not path.exists():
        raise ConfigError(f"missing {path}")
    raw = expand_env(yaml.safe_load(path.read_text()) or {})
    if not isinstance(raw, dict):
        raise ConfigError("config/sources.yaml must be a mapping")
    return parse_watch_config(raw)
