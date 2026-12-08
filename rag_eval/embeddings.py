"""Embedding providers.

The pipeline talks to embeddings through one small interface so the
production provider (OpenAI) and the offline stand-in are interchangeable:

* ``OpenAIEmbedder`` — production path. Uses the OpenAI embeddings API
  (the corpus in production is embedded with the OpenAI API into
  pgvector). Requires the ``openai`` package and ``OPENAI_API_KEY``.
* ``HashingEmbedder`` — deterministic, dependency-free stand-in used for
  local runs and tests. It is NOT a semantic model; it exists so the
  harness runs anywhere with no keys and no network.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Bag-of-words hashing embedder: stable across runs and machines."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class OpenAIEmbedder:
    """OpenAI embeddings via the official SDK (optional dependency)."""

    def __init__(self, model: str = "text-embedding-3-small") -> None:
        try:
            import openai  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on env
            raise RuntimeError(
                "OpenAIEmbedder needs the 'openai' package: pip install openai"
            ) from exc
        import os

        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set")
        self._client = openai.OpenAI()
        self.model = model

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        resp = self._client.embeddings.create(model=self.model, input=list(texts))
        return [item.embedding for item in resp.data]
