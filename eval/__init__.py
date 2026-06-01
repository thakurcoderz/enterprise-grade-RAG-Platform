"""Evaluation framework (PRD §6): retrieval + generation quality metrics.

The harness measures the platform against the PRD targets — Recall@10 > 90%, citation
accuracy > 95%, hallucination < 2% — over a gold dataset with relevance judgments and
adversarial sets (ambiguous, prompt-injection, conflicting, missing-context). Retrieval
metrics are fully deterministic (usable in CI with the in-memory fakes); generation metrics
require a real LLM and run in ``--live`` mode.
"""
