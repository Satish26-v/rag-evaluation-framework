# RAG Evaluation Framework

[![tests](https://github.com/Satish26-v/rag-evaluation-framework/actions/workflows/tests.yml/badge.svg)](https://github.com/Satish26-v/rag-evaluation-framework/actions/workflows/tests.yml)

An evaluation harness for a retrieval-augmented support agent — built
because the agent was giving **confident wrong answers**, and "it sounds
better now" is not a measurement.

The harness runs a fixed question set against the agent, scores every
answer for **grounding** and **hallucination**, and applies a pass/fail
**regression gate**. It still runs as a check before any agent update
ships: if the gate fails, the update does not go out until a human has
read the per-question diff.

## Results (production)

Measured on the production question set — 200 questions built from real
support cases — RAG agent vs. the LLM-only baseline:

| Metric | Change |
|---|---|
| Hallucinated answers | **−40%** |
| Grounding | **+35%** |

The sample data in this repo is synthetic (20 questions, 12 documents)
so the harness can be run and inspected anywhere; the schema, scoring,
and gate are the production design.

## How it works

```
question set ──► retrieve (pgvector) ──► answer ──► score ──► gate ──► report
     (JSONL)         top-k context        agent      grounding    PASS/FAIL
                                                     fact recall
                                                     hallucination
```

- **Question set** (`rag_eval/schema.py`) — one JSONL row per question:
  the question, the *expected facts* a correct answer must contain, the
  source documents that support it, and an `should_abstain` flag for
  questions the corpus cannot answer. The set is versioned like code;
  regressions are tracked per question id.
- **Retrieval + answer** (`rag_eval/pipeline.py`) — the production agent
  retrieves from pgvector (OpenAI embeddings, cosine similarity) and
  answers over that context. This repo ships a deterministic extractive
  stand-in so runs are reproducible offline, plus the LLM-only baseline
  configuration the evaluation originally compared against.
- **Scoring** (`rag_eval/scoring.py`) — deliberately simple token-level
  measures, explainable line by line when the gate blocks a release:
  - *grounding* — fraction of the answer's content tokens that appear in
    the context it was supposed to be grounded in;
  - *fact recall* — fraction of expected facts present in the answer;
  - *hallucination* — a substantive answer with grounding below
    threshold, or any substantive answer to an abstain question.
    Abstaining is always grounded: "I don't know" never hallucinates.
  - run metrics also report the *worst* grounding and fact recall in
    the run, not just the means — one confident wrong answer should
    not hide inside a good average.
- **Gate** (`rag_eval/gate.py`) — absolute thresholds (grounding ≥ 0.80,
  fact recall ≥ 0.60, hallucination rate ≤ 0.05, abstention accuracy =
  1.00) *and* no regression beyond a small epsilon against the stored
  baseline. Exit code 0/1, ready for CI.
- **Per-question diff** (`rag_eval/diff.py`) — a flat mean can hide one
  question getting worse while another improves, so a blocked release
  is reviewed question by question: newly hallucinated answers first,
  then grounding / fact-recall drops beyond the gate's epsilon,
  abstention flips, and lost retrieval hits. Questions added to or
  missing from a run are reported rather than silently skipped.

## Run it

No dependencies for the default path (Python 3.10+):

```bash
# Retrieval-grounded pipeline — passes the gate
python run_eval.py --mode rag --out report-rag.md --metrics-out metrics.json

# LLM-only baseline (canned answers, no retrieval) — fails the gate
python run_eval.py --mode baseline --out report-baseline.md

# Gate a new run against a stored baseline
python run_eval.py --mode rag --baseline-metrics metrics.json

# Tests
python -m pytest tests        # or: python -m unittest discover -s tests
```

Sample-run output (synthetic data, offline embedder):

| Mode | Grounding | Fact recall | Hallucination rate | Gate |
|---|---|---|---|---|
| rag | 1.000 | 0.972 | 0.000 | PASS |
| baseline | 0.437 | 0.111 | 0.650 | FAIL |

## Production wiring

- Swap `HashingEmbedder` → `OpenAIEmbedder` (`--embedder openai`,
  needs `pip install openai` and `OPENAI_API_KEY`) and
  `InMemoryStore` → `PgVectorStore` for the real corpus store; both sit
  behind the same interfaces the harness tests against.
- The production corpus is 500 support documents embedded with the
  OpenAI API into pgvector on PostgreSQL.
- Optional: traces of evaluated runs can be exported to LangSmith for
  inspection alongside the gate report (the gate itself stays local and
  deterministic — it is the release decision, not a dashboard).

## Layout

```
rag_eval/   schema, embeddings, store, pipeline, scoring, gate
data/       sample corpus, sample question set, baseline answer fixtures
tests/      schema, scoring, pipeline, and gate tests
run_eval.py CLI entry point (exit code = gate result)
```
