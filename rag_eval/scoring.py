"""Answer scoring: grounding, fact recall, hallucination.

The failure that motivated this harness: the support agent gave
*confident wrong answers* — fluent text that the documentation did not
support. The scores below are aimed at exactly that failure:

* **grounding** — of the content tokens in the answer, what fraction
  actually appear in the retrieved context? A low score means the answer
  is saying things the retrieved documents never said.
* **fact recall** — of the question's expected facts, what fraction does
  the answer contain? A grounded answer that omits the key fact is still
  a bad answer.
* **hallucination** — a substantive answer whose grounding falls below
  the threshold, or any substantive answer to a question the corpus
  cannot answer (``should_abstain``). Abstaining is always scored as
  grounded: saying "I don't know" never hallucinates.

These are deliberately simple, deterministic token-level measures: the
gate has to be explainable line-by-line when it blocks a release.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .embeddings import tokenize
from .schema import EvalQuestion

ABSTAIN_MARKER = "i don't have enough information"

_STOPWORDS = frozenset(
    "a an the is are was were be been to of for in on at by with and or "
    "you your yours it its this that these those do does did how what "
    "when where which who can could should would i we they he she".split()
)

# Below this grounding score a substantive answer counts as hallucinated.
GROUNDING_THRESHOLD = 0.5


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _STOPWORDS and len(t) > 1}


def is_abstention(answer: str) -> bool:
    return ABSTAIN_MARKER in answer.lower()


def grounding_score(answer: str, context_texts: list[str]) -> float:
    """Fraction of the answer's content tokens supported by the context."""
    if is_abstention(answer):
        return 1.0
    answer_tokens = content_tokens(answer)
    if not answer_tokens:
        return 1.0
    context_tokens: set[str] = set()
    for text in context_texts:
        context_tokens |= content_tokens(text)
    if not context_tokens:
        return 0.0
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def _fact_present(fact: str, answer: str) -> bool:
    fact_tokens = content_tokens(fact)
    if not fact_tokens:
        return True
    return fact_tokens <= content_tokens(answer)


def fact_recall(answer: str, expected_facts: tuple[str, ...]) -> float:
    if not expected_facts:
        return 1.0
    if is_abstention(answer):
        return 0.0
    hits = sum(1 for f in expected_facts if _fact_present(f, answer))
    return hits / len(expected_facts)


@dataclass(frozen=True)
class AnswerScore:
    question_id: str
    grounding: float
    fact_recall: float
    hallucinated: bool
    abstained: bool
    retrieval_hit: bool  # at least one supporting doc was retrieved


def score_answer(
    question: EvalQuestion,
    answer: str,
    context_texts: list[str],
    retrieved_doc_ids: list[str],
) -> AnswerScore:
    abstained = is_abstention(answer)
    grounding = grounding_score(answer, context_texts)
    recall = fact_recall(answer, question.expected_facts)
    if question.should_abstain:
        hallucinated = not abstained
    else:
        hallucinated = (not abstained) and grounding < GROUNDING_THRESHOLD
    retrieval_hit = bool(set(question.source_doc_ids) & set(retrieved_doc_ids))
    return AnswerScore(
        question_id=question.id,
        grounding=grounding,
        fact_recall=recall,
        hallucinated=hallucinated,
        abstained=abstained,
        retrieval_hit=retrieval_hit,
    )


@dataclass(frozen=True)
class RunMetrics:
    questions: int
    mean_grounding: float
    mean_fact_recall: float
    hallucination_rate: float
    abstention_accuracy: float  # fraction of should-abstain questions abstained on
    retrieval_hit_rate: float
    # Worst single answer in the run. A mean can hide one confident wrong
    # answer, which is exactly the failure this harness exists to catch,
    # so the report surfaces the worst case alongside the means.
    worst_grounding: float = 1.0
    worst_fact_recall: float = 1.0  # worst over answerable questions

    def to_dict(self) -> dict:
        return {
            "questions": self.questions,
            "mean_grounding": round(self.mean_grounding, 4),
            "mean_fact_recall": round(self.mean_fact_recall, 4),
            "hallucination_rate": round(self.hallucination_rate, 4),
            "abstention_accuracy": round(self.abstention_accuracy, 4),
            "retrieval_hit_rate": round(self.retrieval_hit_rate, 4),
            "worst_grounding": round(self.worst_grounding, 4),
            "worst_fact_recall": round(self.worst_fact_recall, 4),
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "RunMetrics":
        return cls(
            questions=int(raw["questions"]),
            mean_grounding=float(raw["mean_grounding"]),
            mean_fact_recall=float(raw["mean_fact_recall"]),
            hallucination_rate=float(raw["hallucination_rate"]),
            abstention_accuracy=float(raw["abstention_accuracy"]),
            retrieval_hit_rate=float(raw["retrieval_hit_rate"]),
            # Metrics files written before these fields existed predate
            # them; a run with no recorded worst case defaults to 1.0.
            worst_grounding=float(raw.get("worst_grounding", 1.0)),
            worst_fact_recall=float(raw.get("worst_fact_recall", 1.0)),
        )


def aggregate(scores: list[AnswerScore], questions: list[EvalQuestion]) -> RunMetrics:
    if not scores:
        raise ValueError("no scores to aggregate")
    n = len(scores)
    abstain_qs = {q.id for q in questions if q.should_abstain}
    abstain_scores = [s for s in scores if s.question_id in abstain_qs]
    answerable = [s for s in scores if s.question_id not in abstain_qs]
    return RunMetrics(
        questions=n,
        mean_grounding=sum(s.grounding for s in scores) / n,
        mean_fact_recall=(
            sum(s.fact_recall for s in answerable) / len(answerable) if answerable else 1.0
        ),
        hallucination_rate=sum(1 for s in scores if s.hallucinated) / n,
        abstention_accuracy=(
            sum(1 for s in abstain_scores if s.abstained) / len(abstain_scores)
            if abstain_scores
            else 1.0
        ),
        retrieval_hit_rate=(
            sum(1 for s in answerable if s.retrieval_hit) / len(answerable)
            if answerable
            else 1.0
        ),
        worst_grounding=min(s.grounding for s in scores),
        worst_fact_recall=(
            min(s.fact_recall for s in answerable) if answerable else 1.0
        ),
    )
