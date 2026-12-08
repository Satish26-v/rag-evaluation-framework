"""Answer pipelines under evaluation.

Two answerers share one harness:

* ``ExtractiveAnswerer`` — the retrieval-grounded answerer. It composes
  the answer only from sentences in the retrieved documents and abstains
  when nothing retrieved is relevant. It stands in for the production
  RAG agent (an LLM answering over retrieved pgvector context) with a
  deterministic, offline implementation.
* ``ParametricAnswerer`` — the LLM-only baseline: answers with no
  retrieval at all, from canned responses. This is the configuration the
  evaluation originally compared against; its confident, unsupported
  answers are what the hallucination score exists to catch.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from .embeddings import Embedder
from .schema import EvalQuestion
from .scoring import content_tokens
from .store import SearchResult, VectorStore

ABSTAIN_ANSWER = (
    "I don't have enough information in the support documentation to answer that."
)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

# A sentence must share at least this many content tokens with the
# question to seed an answer; below that, the honest answer is "I don't
# know".
SEED_OVERLAP = 2


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]


class Answerer(ABC):
    @abstractmethod
    def answer(self, question: EvalQuestion, contexts: list[SearchResult]) -> str: ...


class ExtractiveAnswerer(Answerer):
    """Answers strictly from retrieved sentences; abstains otherwise.

    Selection: sentences sharing >= SEED_OVERLAP content tokens with the
    question seed the answer; their immediate neighbours in the same
    document are included as context (procedures span sentences), then
    any remaining slots go to weaker matches. If no sentence seeds, the
    answerer abstains rather than guessing.
    """

    def __init__(self, max_sentences: int = 4) -> None:
        self.max_sentences = max_sentences

    def answer(self, question: EvalQuestion, contexts: list[SearchResult]) -> str:
        q_tokens = content_tokens(question.question)
        # (doc_position, sentence_index, sentence, overlap)
        all_sentences: list[tuple[int, int, str, int]] = []
        for doc_pos, result in enumerate(contexts):
            for idx, sentence in enumerate(split_sentences(result.document.text)):
                overlap = len(q_tokens & content_tokens(sentence))
                all_sentences.append((doc_pos, idx, sentence, overlap))

        seeds = [s for s in all_sentences if s[3] >= SEED_OVERLAP]
        if not seeds:
            return ABSTAIN_ANSWER

        chosen: dict[tuple[int, int], str] = {}
        for doc_pos, idx, sentence, _ in seeds:
            chosen[(doc_pos, idx)] = sentence
        # Neighbours of seeds, same document, in reading order.
        by_key = {(d, i): s for d, i, s, _ in all_sentences}
        for doc_pos, idx, _, _ in list(seeds):
            for neighbour in (idx - 1, idx + 1):
                if (doc_pos, neighbour) in by_key and len(chosen) < self.max_sentences:
                    chosen[(doc_pos, neighbour)] = by_key[(doc_pos, neighbour)]
        # Fill remaining slots with the strongest weaker matches.
        if len(chosen) < self.max_sentences:
            rest = sorted(
                (s for s in all_sentences if (s[0], s[1]) not in chosen and s[3] >= 1),
                key=lambda s: -s[3],
            )
            for doc_pos, idx, sentence, _ in rest:
                if len(chosen) >= self.max_sentences:
                    break
                chosen[(doc_pos, idx)] = sentence

        ordered = [chosen[key] for key in sorted(chosen)]
        return " ".join(ordered)


class ParametricAnswerer(Answerer):
    """LLM-only baseline stand-in: canned answers, no retrieval."""

    def __init__(self, canned_answers: dict[str, str]) -> None:
        self._canned = canned_answers

    def answer(self, question: EvalQuestion, contexts: list[SearchResult]) -> str:
        return self._canned.get(question.id, ABSTAIN_ANSWER)


class RAGPipeline:
    """retrieve -> answer, returning everything the scorer needs."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        answerer: Answerer,
        k: int = 4,
        use_retrieval: bool = True,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.answerer = answerer
        self.k = k
        self.use_retrieval = use_retrieval

    def run(self, question: EvalQuestion) -> tuple[str, list[SearchResult]]:
        contexts = (
            self.store.search(question.question, self.embedder, k=self.k)
            if self.use_retrieval
            else []
        )
        return self.answerer.answer(question, contexts), contexts
