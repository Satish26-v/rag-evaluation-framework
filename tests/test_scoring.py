import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_eval.schema import EvalQuestion
from rag_eval.scoring import fact_recall, grounding_score, score_answer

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


if __name__ == "__main__":
    unittest.main()
