"""Vector stores.

Production stores embeddings in **pgvector** on PostgreSQL and retrieves
by cosine similarity search. ``PgVectorStore`` below is that interface,
implemented against psycopg when it is installed. ``InMemoryStore`` is
the local stand-in with identical semantics, used for offline runs and
tests — the harness code above the store never knows which one it has.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from .embeddings import Embedder


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class SearchResult:
    document: Document
    score: float


class VectorStore(ABC):
    @abstractmethod
    def add(self, documents: list[Document], embedder: Embedder) -> None: ...

    @abstractmethod
    def search(self, query: str, embedder: Embedder, k: int = 4) -> list[SearchResult]: ...

    @abstractmethod
    def __len__(self) -> int: ...


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class InMemoryStore(VectorStore):
    """Cosine-similarity store kept in process memory."""

    def __init__(self) -> None:
        self._docs: list[Document] = []
        self._vectors: list[list[float]] = []

    def add(self, documents: list[Document], embedder: Embedder) -> None:
        vectors = embedder.embed_many([f"{d.title}\n{d.text}" for d in documents])
        self._docs.extend(documents)
        self._vectors.extend(vectors)

    def search(self, query: str, embedder: Embedder, k: int = 4) -> list[SearchResult]:
        if not self._docs:
            return []
        qv = embedder.embed(query)
        scored = [
            SearchResult(doc, _cosine(qv, vec))
            for doc, vec in zip(self._docs, self._vectors)
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]

    def __len__(self) -> int:
        return len(self._docs)


class PgVectorStore(VectorStore):
    """pgvector on PostgreSQL — the production store.

    Expects a table created by ``create_schema``:

        CREATE EXTENSION IF NOT EXISTS vector;
        CREATE TABLE documents (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            embedding vector
        );

    Retrieval uses the cosine-distance operator ``<=>`` with an HNSW
    index for approximate nearest-neighbour search.
    """

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on env
            raise RuntimeError(
                "PgVectorStore needs psycopg: pip install 'psycopg[binary]'"
            ) from exc
        import psycopg

        self._conn = psycopg.connect(dsn)

    def create_schema(self, dim: int) -> None:  # pragma: no cover - needs a DB
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                "CREATE TABLE IF NOT EXISTS documents ("
                "id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL, "
                f"embedding vector({dim}))"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS documents_embedding_hnsw "
                "ON documents USING hnsw (embedding vector_cosine_ops)"
            )
        self._conn.commit()

    def add(self, documents: list[Document], embedder: Embedder) -> None:  # pragma: no cover
        vectors = embedder.embed_many([f"{d.title}\n{d.text}" for d in documents])
        with self._conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO documents (id, title, body, embedding) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title, "
                "body = EXCLUDED.body, embedding = EXCLUDED.embedding",
                [(d.id, d.title, d.text, v) for d, v in zip(documents, vectors)],
            )
        self._conn.commit()

    def search(self, query: str, embedder: Embedder, k: int = 4) -> list[SearchResult]:  # pragma: no cover
        qv = embedder.embed(query)
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT id, title, body, 1 - (embedding <=> %s::vector) AS score "
                "FROM documents ORDER BY embedding <=> %s::vector LIMIT %s",
                (qv, qv, k),
            )
            rows = cur.fetchall()
        return [SearchResult(Document(r[0], r[1], r[2]), float(r[3])) for r in rows]

    def __len__(self) -> int:  # pragma: no cover
        with self._conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM documents")
            return int(cur.fetchone()[0])


def load_corpus(path: str | Path) -> list[Document]:
    docs: list[Document] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            try:
                docs.append(Document(id=raw["id"], title=raw["title"], text=raw["text"]))
            except KeyError as exc:
                raise ValueError(f"{path}:{lineno}: corpus doc missing {exc}") from exc
    if not docs:
        raise ValueError(f"{path}: corpus is empty")
    return docs
