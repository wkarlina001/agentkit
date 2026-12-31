"""Embedding backends. Default: an OpenAI-compatible /v1/embeddings endpoint (Ollama)."""

from __future__ import annotations

import os
from typing import Protocol

import numpy as np

from ..config import ConfigError, EmbeddingsConfig


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _normalise(vectors: list[list[float]]) -> list[list[float]]:
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).tolist()


class OpenAICompatEmbedder:
    def __init__(self, base_url: str, model: str, api_key_env: str | None = None, batch_size: int = 32):
        from openai import OpenAI

        api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.client = OpenAI(base_url=base_url, api_key=api_key or "not-needed")
        self.model = model
        self.batch_size = max(1, batch_size)

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            data = sorted(resp.data, key=lambda d: d.index)
            out.extend(d.embedding for d in data)
        return _normalise(out) if out else []


class SentenceTransformersEmbedder:
    """Optional: `uv add sentence-transformers`. Runs the model in-process (torch)."""

    def __init__(self, model: str, batch_size: int = 32):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ConfigError("embeddings backend 'sentence_transformers' needs `uv add sentence-transformers`") from e
        self.model = model
        self.batch_size = batch_size
        self._st = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._st.encode(texts, batch_size=self.batch_size, normalize_embeddings=True)
        return [v.tolist() for v in vecs]


def make_embedder(cfg: EmbeddingsConfig) -> Embedder:
    if cfg.backend == "openai_compat":
        if not cfg.base_url:
            raise ConfigError("embeddings.base_url is empty (is OLLAMA_BASE_URL set?)")
        return OpenAICompatEmbedder(cfg.base_url, cfg.model, cfg.api_key_env, cfg.batch_size)
    if cfg.backend == "sentence_transformers":
        return SentenceTransformersEmbedder(cfg.model, cfg.batch_size)
    raise ConfigError(f"unknown embeddings backend '{cfg.backend}'")
