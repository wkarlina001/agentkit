"""Field watcher: collect new work from configured sources, dedupe, triage, write a digest."""

from .config import SourceSpec, Topic, WatchConfig, load_watch_config
from .items import Item, dedupe

__all__ = ["Item", "SourceSpec", "Topic", "WatchConfig", "dedupe", "load_watch_config"]
