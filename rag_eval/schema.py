"""Evaluation question-set schema.

The question set is the contract of the whole harness. In production the
set was built from real support cases (200 questions); here the format is
identical and the sample data under ``data/`` is synthetic.

One JSON object per line (JSONL):

    {
      "id": "q001",
      "question": "How do I restart my modem?",
      "expected_facts": ["unplug the power cable", "wait 30 seconds"],
      "source_doc_ids": ["doc-modem-restart"],
      "category": "troubleshooting",
      "should_abstain": false
    }

Fields:
    id             unique, stable across runs (regressions are tracked per id)
    question       the question exactly as a user would ask it
    expected_facts key phrases a correct answer must contain (scored by
                   token-subset match, so wording may vary)
    source_doc_ids corpus documents that support the answer; retrieval is
                   scored against these
    category       free-form grouping for per-category reporting
    should_abstain true when the corpus cannot answer the question; a
                   substantive answer to such a question is a hallucination
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    expected_facts: tuple[str, ...] = ()
    source_doc_ids: tuple[str, ...] = ()
    category: str = "general"
    should_abstain: bool = False

    def validate(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError("question id must be a non-empty string")
        if not self.question.strip():
            raise ValueError(f"{self.id}: question text is empty")
        if self.should_abstain and self.expected_facts:
            raise ValueError(
                f"{self.id}: an abstain question must not list expected_facts"
            )
        if not self.should_abstain and not self.expected_facts:
            raise ValueError(
                f"{self.id}: a non-abstain question needs at least one expected fact"
            )


def question_from_dict(raw: dict) -> EvalQuestion:
    q = EvalQuestion(
        id=raw["id"],
        question=raw["question"],
        expected_facts=tuple(raw.get("expected_facts", ())),
        source_doc_ids=tuple(raw.get("source_doc_ids", ())),
        category=raw.get("category", "general"),
        should_abstain=bool(raw.get("should_abstain", False)),
    )
    q.validate()
    return q


def load_questions(path: str | Path) -> list[EvalQuestion]:
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                q = question_from_dict(json.loads(line))
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{lineno}: invalid question: {exc}") from exc
            if q.id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate question id {q.id!r}")
            seen.add(q.id)
            questions.append(q)
    if not questions:
        raise ValueError(f"{path}: question set is empty")
    return questions


@dataclass
class QuestionSetStats:
    total: int = 0
    abstain: int = 0
    categories: dict[str, int] = field(default_factory=dict)


def summarize(questions: list[EvalQuestion]) -> QuestionSetStats:
    stats = QuestionSetStats(total=len(questions))
    for q in questions:
        if q.should_abstain:
            stats.abstain += 1
        stats.categories[q.category] = stats.categories.get(q.category, 0) + 1
    return stats
