import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_eval.schema import EvalQuestion
from rag_eval.scoring import aggregate, fact_recall, grounding_score, score_answer

CONTEXT = [
    "To restart the modem, unplug the power cable from the back of the modem. "
    "Wait 30 seconds before plugging the power cable back in."
]
QUESTION = EvalQuestion(
    id="t1",
    question="How do I restart my modem?",
    expected_facts=("unplug the power cable", "wait 30 seconds"),
    source_doc_ids=("doc-modem-restart",),
)


class TestScoring(unittest.TestCase):
    def test_grounded_answer_scores_high(self):
        answer = "Unplug the power cable from the back of the modem and wait 30 seconds."
        self.assertGreaterEqual(grounding_score(answer, CONTEXT), 0.9)
        self.assertEqual(fact_recall(answer, QUESTION.expected_facts), 1.0)
        score = score_answer(QUESTION, answer, CONTEXT, ["doc-modem-restart"])
        self.assertFalse(score.hallucinated)
        self.assertTrue(score.retrieval_hit)

    def test_fabricated_answer_is_flagged(self):
        answer = "Hold the reset button for 30 seconds and call the premium support line."
        score = score_answer(QUESTION, answer, CONTEXT, ["doc-modem-restart"])
        self.assertLess(score.grounding, 0.5)
        self.assertTrue(score.hallucinated)

    def test_abstention_is_grounded_but_recall_zero(self):
        answer = "I don't have enough information in the support documentation to answer that."
        score = score_answer(QUESTION, answer, CONTEXT, [])
        self.assertEqual(score.grounding, 1.0)
        self.assertEqual(score.fact_recall, 0.0)
        self.assertFalse(score.hallucinated)
        self.assertTrue(score.abstained)

    def test_answering_an_abstain_question_is_a_hallucination(self):
        q = EvalQuestion(id="t2", question="Unanswerable?", should_abstain=True)
        score = score_answer(q, "The answer is definitely 42 units.", [], [])
        self.assertTrue(score.hallucinated)

    def test_aggregate_reports_worst_case_not_just_means(self):
        good = score_answer(
            QUESTION,
            "Unplug the power cable from the back of the modem and wait 30 seconds.",
            CONTEXT,
            ["doc-modem-restart"],
        )
        bad = score_answer(
            QUESTION,
            "Hold the reset button for 30 seconds and call the premium support line.",
            CONTEXT,
            ["doc-modem-restart"],
        )
        metrics = aggregate([good, bad], [QUESTION, QUESTION])
        self.assertEqual(metrics.questions, 2)
        self.assertEqual(metrics.worst_grounding, bad.grounding)
        self.assertEqual(metrics.worst_fact_recall, bad.fact_recall)
        self.assertLess(metrics.worst_grounding, metrics.mean_grounding)
        # Round-trip through JSON: old metrics files without the new
        # fields still load, defaulting the worst case to 1.0.
        from rag_eval.scoring import RunMetrics

        legacy = RunMetrics.from_dict(
            {
                "questions": 2,
                "mean_grounding": 0.9,
                "mean_fact_recall": 0.8,
                "hallucination_rate": 0.0,
                "abstention_accuracy": 1.0,
                "retrieval_hit_rate": 1.0,
            }
        )
        self.assertEqual(legacy.worst_grounding, 1.0)
        self.assertEqual(legacy.worst_fact_recall, 1.0)
        # to_dict() rounds to 4 decimals, so compare the round-tripped
        # dicts rather than the unrounded dataclass.
        self.assertEqual(
            RunMetrics.from_dict(metrics.to_dict()).to_dict(), metrics.to_dict()
        )


if __name__ == "__main__":
    unittest.main()
