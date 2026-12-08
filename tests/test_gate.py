import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_eval.gate import evaluate_gate
from rag_eval.scoring import RunMetrics

GOOD = RunMetrics(
    questions=200,
    mean_grounding=0.91,
    mean_fact_recall=0.83,
    hallucination_rate=0.01,
    abstention_accuracy=1.0,
    retrieval_hit_rate=0.95,
)


class TestGate(unittest.TestCase):
    def test_good_run_passes(self):
        self.assertTrue(evaluate_gate(GOOD).passed)

    def test_hallucination_spike_fails(self):
        bad = RunMetrics(200, 0.9, 0.8, 0.12, 1.0, 0.95)
        result = evaluate_gate(bad)
        self.assertFalse(result.passed)
        self.assertTrue(any("hallucination" in f for f in result.failures))

    def test_regression_vs_baseline_fails_even_under_thresholds(self):
        worse = RunMetrics(200, 0.86, 0.82, 0.045, 1.0, 0.95)
        result = evaluate_gate(worse, baseline=GOOD)
        self.assertFalse(result.passed)
        self.assertTrue(any("regression" in f for f in result.failures))

    def test_small_wobble_within_epsilon_passes(self):
        close = RunMetrics(200, 0.90, 0.82, 0.025, 1.0, 0.95)
        self.assertTrue(evaluate_gate(close, baseline=GOOD).passed)


if __name__ == "__main__":
    unittest.main()
