import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_eval.diff import diff_runs, render_diff
from rag_eval.scoring import AnswerScore


def score(qid, grounding=0.95, recall=1.0, hallucinated=False,
          abstained=False, hit=True):
    return AnswerScore(
        question_id=qid,
        grounding=grounding,
        fact_recall=recall,
        hallucinated=hallucinated,
        abstained=abstained,
        retrieval_hit=hit,
    )


class TestDiff(unittest.TestCase):
    def test_identical_runs_have_no_regressions(self):
        run = [score("q1"), score("q2", grounding=0.9)]
        self.assertEqual(diff_runs(run, list(run)), [])
        self.assertIn("No per-question regressions", render_diff([]))

    def test_small_wobble_within_epsilon_is_ignored(self):
        base = [score("q1", grounding=0.95, recall=1.0)]
        cur = [score("q1", grounding=0.94, recall=0.99)]
        self.assertEqual(diff_runs(base, cur), [])

    def test_new_hallucination_is_flagged_first(self):
        base = [score("q1"), score("q2")]
        cur = [
            score("q1", grounding=0.80),  # grounding drop only
            score("q2", grounding=0.30, hallucinated=True),
        ]
        diffs = diff_runs(base, cur)
        self.assertEqual([d.question_id for d in diffs], ["q2", "q1"])
        self.assertIn("newly hallucinated", diffs[0].changes)
        self.assertTrue(any("grounding" in c for c in diffs[0].changes))

    def test_flat_mean_can_still_hide_a_regression(self):
        # q1 improves exactly as much as q2 worsens: the mean is flat,
        # so the gate sees nothing, but the diff must catch q2.
        base = [score("q1", grounding=0.80), score("q2", grounding=1.0)]
        cur = [score("q1", grounding=1.0), score("q2", grounding=0.80)]
        diffs = diff_runs(base, cur)
        self.assertEqual([d.question_id for d in diffs], ["q2"])

    def test_abstention_and_retrieval_flips_are_flagged(self):
        base = [score("q1", abstained=True, recall=0.0), score("q2")]
        cur = [
            score("q1", grounding=0.4, recall=0.0, hallucinated=True),
            score("q2", hit=False),
        ]
        by_id = {d.question_id: d.changes for d in diff_runs(base, cur)}
        self.assertIn("stopped abstaining", by_id["q1"])
        self.assertIn("lost retrieval hit", by_id["q2"])

    def test_fact_recall_drop_is_flagged(self):
        base = [score("q1", recall=1.0)]
        cur = [score("q1", recall=0.5)]
        diffs = diff_runs(base, cur)
        self.assertEqual(len(diffs), 1)
        self.assertAlmostEqual(diffs[0].fact_recall_delta, -0.5)

    def test_added_and_missing_questions_are_reported(self):
        diffs = diff_runs([score("q1")], [score("q2")])
        changes = {d.question_id: d.changes for d in diffs}
        self.assertIn("missing from current run", changes["q1"])
        self.assertIn("new question, no baseline", changes["q2"])
        self.assertIn("2 question(s) regressed", render_diff(diffs))


if __name__ == "__main__":
    unittest.main()
