import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_eval.schema import load_questions, question_from_dict, summarize

DATA = Path(__file__).parent.parent / "data"


class TestSchema(unittest.TestCase):
    def test_sample_set_loads(self):
        questions = load_questions(DATA / "questions_sample.jsonl")
        self.assertEqual(len(questions), 20)
        stats = summarize(questions)
        self.assertEqual(stats.abstain, 2)
        self.assertIn("troubleshooting", stats.categories)

    def test_abstain_question_must_not_have_facts(self):
        with self.assertRaises(ValueError):
            question_from_dict(
                {
                    "id": "bad",
                    "question": "Q?",
                    "expected_facts": ["something"],
                    "should_abstain": True,
                }
            )

    def test_answerable_question_needs_facts(self):
        with self.assertRaises(ValueError):
            question_from_dict({"id": "bad", "question": "Q?", "expected_facts": []})


if __name__ == "__main__":
    unittest.main()
