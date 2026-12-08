"""rag_eval — evaluation harness for a retrieval-augmented support agent.

The harness answers one question before any agent change ships:
"did this change make the agent's answers more grounded, or less?"

It runs a fixed question set against a retrieval pipeline, scores every
answer for grounding and hallucination, and compares the run against
thresholds (and optionally a stored baseline) as a pass/fail gate.
"""

__all__ = ["schema", "embeddings", "store", "pipeline", "scoring", "gate"]
__version__ = "1.0.0"
