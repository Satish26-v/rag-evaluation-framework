"""The regression gate.

A run passes only if it clears absolute thresholds AND does not regress
against the stored baseline. This gate runs before any agent update
ships; a failure blocks the release until a human looks at the
per-question diff. Thresholds are deliberately boring numbers that a
reviewer can argue about in a pull request.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .scoring import RunMetrics

# A metric may wobble by this much between runs without counting as a
# regression (embedding / model nondeterminism).
EPSILON = 0.02


@dataclass(frozen=True)
class GateThresholds:
    min_grounding: float = 0.80
    min_fact_recall: float = 0.60
    max_hallucination_rate: float = 0.05
    min_abstention_accuracy: float = 1.00


@dataclass
class GateResult:
    passed: bool
    checks: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


def evaluate_gate(
    current: RunMetrics,
    baseline: RunMetrics | None = None,
    thresholds: GateThresholds = GateThresholds(),
) -> GateResult:
    result = GateResult(passed=True)

    def check(ok: bool, label: str) -> None:
        (result.checks if ok else result.failures).append(label)
        if not ok:
            result.passed = False

    check(
        current.mean_grounding >= thresholds.min_grounding,
        f"mean grounding {current.mean_grounding:.3f} >= {thresholds.min_grounding:.2f}",
    )
    check(
        current.mean_fact_recall >= thresholds.min_fact_recall,
        f"mean fact recall {current.mean_fact_recall:.3f} >= {thresholds.min_fact_recall:.2f}",
    )
    check(
        current.hallucination_rate <= thresholds.max_hallucination_rate,
        f"hallucination rate {current.hallucination_rate:.3f} <= {thresholds.max_hallucination_rate:.2f}",
    )
    check(
        current.abstention_accuracy >= thresholds.min_abstention_accuracy,
        f"abstention accuracy {current.abstention_accuracy:.3f} >= {thresholds.min_abstention_accuracy:.2f}",
    )

    if baseline is not None:
        check(
            current.hallucination_rate <= baseline.hallucination_rate + EPSILON,
            "no hallucination regression vs baseline "
            f"({current.hallucination_rate:.3f} vs {baseline.hallucination_rate:.3f})",
        )
        check(
            current.mean_grounding >= baseline.mean_grounding - EPSILON,
            "no grounding regression vs baseline "
            f"({current.mean_grounding:.3f} vs {baseline.mean_grounding:.3f})",
        )
        check(
            current.mean_fact_recall >= baseline.mean_fact_recall - EPSILON,
            "no fact-recall regression vs baseline "
            f"({current.mean_fact_recall:.3f} vs {baseline.mean_fact_recall:.3f})",
        )
    return result


def render_report(
    metrics: RunMetrics,
    gate: GateResult,
    per_question: list[dict],
    mode: str,
) -> str:
    lines = [
        f"# Evaluation report ({mode})",
        "",
        f"- Questions: {metrics.questions}",
        f"- Mean grounding: {metrics.mean_grounding:.3f}",
        f"- Worst grounding: {metrics.worst_grounding:.3f}",
        f"- Mean fact recall: {metrics.mean_fact_recall:.3f}",
        f"- Worst fact recall: {metrics.worst_fact_recall:.3f}",
        f"- Hallucination rate: {metrics.hallucination_rate:.3f}",
        f"- Abstention accuracy: {metrics.abstention_accuracy:.3f}",
        f"- Retrieval hit rate: {metrics.retrieval_hit_rate:.3f}",
        "",
        f"## Gate: {'PASS' if gate.passed else 'FAIL'}",
        "",
    ]
    for label in gate.checks:
        lines.append(f"- PASS: {label}")
    for label in gate.failures:
        lines.append(f"- FAIL: {label}")
    lines += ["", "## Per-question detail", ""]
    lines.append("| id | grounding | fact recall | hallucinated | abstained | retrieval hit |")
    lines.append("|---|---|---|---|---|---|")
    for row in per_question:
        lines.append(
            "| {id} | {grounding:.2f} | {fact_recall:.2f} | {hallucinated} | "
            "{abstained} | {retrieval_hit} |".format(**row)
        )
    return "\n".join(lines) + "\n"
