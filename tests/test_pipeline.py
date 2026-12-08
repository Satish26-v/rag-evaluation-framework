import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_eval.embeddings import HashingEmbedder
from rag_eval.pipeline import ExtractiveAnswerer, RAGPipeline
from rag_eval.schema import load_questions
from rag_eval.scoring import aggregate, score_answer
from rag_eval.store import InMemoryStore, load_corpus

DATA = Path(__file__).parent.parent / "data"


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = load_questions(DATA / "questions_sample.jsonl")
        cls.corpus = load_corpus(DATA / "corpus_sample.jsonl")
        cls.embedder = HashingEmbedder()
        store = InMemoryStore()
        store.add(cls.corpus, cls.embedder)
        cls.pipeline = RAGPipeline(store, cls.embedder, ExtractiveAnswerer())

    def _run(self, qid):
        q = next(q for q in self.questions if q.id == qid)
        answer, contexts = self.pipeline.run(q)
        score = score_answer(
            q, answer, [r.document.text for r in contexts], [r.document.id for r in contexts]
        )
        return answer, score

    def test_answers_procedure_question_with_facts(self):
        answer, score = self._run("q001")
        self.assertIn("unplug the power cable", answer.lower())
        self.assertIn("30 seconds", answer)
        self.assertFalse(score.hallucinated)

    def test_abstains_on_out_of_scope_question(self):
        _, score = self._run("q019")
        self.assertTrue(score.abstained)
        self.assertFalse(score.hallucinated)

    def test_full_sample_run_is_clean(self):
        scores = []
        for q in self.questions:
            answer, contexts = self.pipeline.run(q)
            scores.append(
                score_answer(
                    q,
                    answer,
                    [r.document.text for r in contexts],
                    [r.document.id for r in contexts],
                )
            )
        metrics = aggregate(scores, self.questions)
        self.assertEqual(metrics.hallucination_rate, 0.0)
        self.assertEqual(metrics.abstention_accuracy, 1.0)
        self.assertGreaterEqual(metrics.mean_fact_recall, 0.6)


if __name__ == "__main__":
    unittest.main()
