"""Rerankers. Default: a fastembed ONNX cross-encoder (no torch)."""

from __future__ import annotations

import os
from typing import Protocol

from ..config import ConfigError, RerankerConfig

# Public models need no token. A stale token saved by an old `huggingface-cli login`
# makes every download fail with 401, so do not send one unless HF_TOKEN is set.
if not os.environ.get("HF_TOKEN"):
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


class Reranker(Protocol):
    model: str

    def scores(self, query: str, texts: list[str]) -> list[float]: ...


class FastembedReranker:
    def __init__(self, model: str):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as e:
            raise ConfigError("reranker backend 'fastembed' needs `uv sync --extra rerank`") from e
        self.model = model
        self._encoder = TextCrossEncoder(model_name=model)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self._encoder.rerank(query, texts)]


def make_reranker(cfg: RerankerConfig) -> Reranker | None:
    if cfg.backend in ("none", "", None):
        return None
    if cfg.backend == "fastembed":
        return FastembedReranker(cfg.model or "BAAI/bge-reranker-v2-m3-int8")
    raise ConfigError(f"unknown reranker backend '{cfg.backend}'")
