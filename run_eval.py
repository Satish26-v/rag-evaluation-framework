#!/usr/bin/env python3
"""Run the evaluation set and apply the regression gate.

Usage:
    # Retrieval-grounded pipeline (the configuration that ships):
    python run_eval.py --mode rag --out report-rag.md

    # LLM-only baseline (canned answers, no retrieval):
    python run_eval.py --mode baseline --out report-baseline.md

    # Gate a new run against a stored baseline metrics file:
    python run_eval.py --mode rag --baseline-metrics baseline-metrics.json

Exit code is 0 when the gate passes, 1 when it fails — wire it into CI
so a failing evaluation blocks the release.

Scoring note: in ``rag`` mode answers are grounded against the context
the pipeline actually retrieved. In ``baseline`` mode there is no
retrieval, so answers are grounded against each question's gold source
documents — what the answer *should* have been grounded in. That is the
fair comparison, and it is how the production numbers were produced.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from rag_eval.embeddings import HashingEmbedder, OpenAIEmbedder
from rag_eval.gate import evaluate_gate, render_report
from rag_eval.pipeline import ExtractiveAnswerer, ParametricAnswerer, RAGPipeline
from rag_eval.schema import load_questions
from rag_eval.scoring import RunMetrics, aggregate, score_answer
from rag_eval.store import InMemoryStore, load_corpus

DATA = Path(__file__).parent / "data"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["rag", "baseline"], default="rag")
    parser.add_argument("--questions", default=str(DATA / "questions_sample.jsonl"))
    parser.add_argument("--corpus", default=str(DATA / "corpus_sample.jsonl"))
    parser.add_argument("--baseline-answers", default=str(DATA / "baseline_answers.json"))
    parser.add_argument("--baseline-metrics", help="JSON metrics of a previous run")
    parser.add_argument("--out", help="write the markdown report here")
    parser.add_argument("--metrics-out", help="write run metrics JSON here")
    parser.add_argument("--embedder", choices=["hashing", "openai"], default="hashing")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    corpus = load_corpus(args.corpus)
    docs_by_id = {d.id: d for d in corpus}
    embedder = OpenAIEmbedder() if args.embedder == "openai" else HashingEmbedder()

    store = InMemoryStore()
    store.add(corpus, embedder)

    if args.mode == "rag":
        pipeline = RAGPipeline(store, embedder, ExtractiveAnswerer())
    else:
        canned = json.loads(Path(args.baseline_answers).read_text(encoding="utf-8"))
        pipeline = RAGPipeline(
            store, embedder, ParametricAnswerer(canned), use_retrieval=False
        )

    scores = []
    per_question = []
    for q in questions:
        answer, contexts = pipeline.run(q)
        if args.mode == "rag":
            context_texts = [r.document.text for r in contexts]
            retrieved_ids = [r.document.id for r in contexts]
        else:  # baseline: ground against the gold source documents
            context_texts = [
                docs_by_id[doc_id].text for doc_id in q.source_doc_ids if doc_id in docs_by_id
            ]
            retrieved_ids = []
        score = score_answer(q, answer, context_texts, retrieved_ids)
        scores.append(score)
        per_question.append(
            {
                "id": score.question_id,
                "grounding": score.grounding,
                "fact_recall": score.fact_recall,
                "hallucinated": score.hallucinated,
                "abstained": score.abstained,
                "retrieval_hit": score.retrieval_hit,
            }
        )

    metrics = aggregate(scores, questions)
    baseline = None
    if args.baseline_metrics:
        baseline = RunMetrics.from_dict(
            json.loads(Path(args.baseline_metrics).read_text(encoding="utf-8"))
        )
    gate = evaluate_gate(metrics, baseline)
    report = render_report(metrics, gate, per_question, args.mode)

    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
    if args.metrics_out:
        Path(args.metrics_out).write_text(
            json.dumps(metrics.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
    print(report)
    return 0 if gate.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
