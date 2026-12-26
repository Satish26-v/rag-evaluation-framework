"""Per-question regression diff between two evaluation runs.

The gate (``gate.py``) works on run-level means, and a mean can stay
flat while individual questions get worse — one question starts
hallucinating, another stops retrieving its supporting document, and
the averages barely move. When the gate blocks a release, the first
thing a reviewer needs is *which* questions changed, so this module
diffs the per-question scores of a baseline run against the current
run and reports only the regressions, worst first.
"""

from __future__ import annotations

from dataclasses import dataclass

from .scoring import AnswerScore

# Same wobble allowance as the gate: a per-question score may move by
# this much between runs without counting as a regression.
EPSILON = 0.02


@dataclass(frozen=True)
class QuestionDiff:
    question_id: str
    changes: tuple[str, ...]
    grounding_delta: float
    fact_recall_delta: float


def _regressions(base: AnswerScore, cur: AnswerScore, epsilon: float) -> list[str]:
    changes = []
    if cur.hallucinated and not base.hallucinated:
        changes.append("newly hallucinated")
    if base.abstained and not cur.abstained:
        changes.append("stopped abstaining")
    if cur.abstained and not base.abstained:
        changes.append("started abstaining on an answered question")
    if base.retrieval_hit and not cur.retrieval_hit:
        changes.append("lost retrieval hit")
    if cur.grounding < base.grounding - epsilon:
        changes.append(
            f"grounding {base.grounding:.2f} -> {cur.grounding:.2f}"
        )
    if cur.fact_recall < base.fact_recall - epsilon:
        changes.append(
            f"fact recall {base.fact_recall:.2f} -> {cur.fact_recall:.2f}"
        )
    return changes


def diff_runs(
    baseline: list[AnswerScore],
    current: list[AnswerScore],
    epsilon: float = EPSILON,
) -> list[QuestionDiff]:
    """Regressions of ``current`` vs ``baseline``, worst grounding drop first.

    Questions present in only one run are reported too: a question that
    silently drops out of the set would otherwise hide its regression,
    and a newly added question has no baseline to be judged against.
    """
    base_by_id = {s.question_id: s for s in baseline}
    cur_by_id = {s.question_id: s for s in current}
    diffs = []
    for qid, cur in cur_by_id.items():
        base = base_by_id.get(qid)
        if base is None:
            diffs.append(QuestionDiff(qid, ("new question, no baseline",), 0.0, 0.0))
            continue
        changes = _regressions(base, cur, epsilon)
        if changes:
            diffs.append(
                QuestionDiff(
                    question_id=qid,
                    changes=tuple(changes),
                    grounding_delta=cur.grounding - base.grounding,
                    fact_recall_delta=cur.fact_recall - base.fact_recall,
                )
            )
    for qid in base_by_id:
        if qid not in cur_by_id:
            diffs.append(QuestionDiff(qid, ("missing from current run",), 0.0, 0.0))
    # Newly hallucinated first, then by largest grounding drop.
    return sorted(
        diffs,
        key=lambda d: (
            "newly hallucinated" not in d.changes,
            d.grounding_delta,
            d.question_id,
        ),
    )


def render_diff(diffs: list[QuestionDiff]) -> str:
    if not diffs:
        return "No per-question regressions vs baseline.\n"
    lines = [f"{len(diffs)} question(s) regressed vs baseline:", ""]
    for d in diffs:
        lines.append(f"- {d.question_id}: {'; '.join(d.changes)}")
    return "\n".join(lines) + "\n"
