"""Offline evaluation metrics for RAG quality.

Implemented from first principles (token-overlap based) so the suite runs in
CI with no API key and deterministic results. See docs/integrations.md for
how DeepEval / Ragas / LangSmith plug into the same interfaces.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .retrieval import tokenize


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]


def _overlap_ratio(claim_tokens: set[str], context_tokens: set[str]) -> float:
    if not claim_tokens:
        return 1.0
    return len(claim_tokens & context_tokens) / len(claim_tokens)


def faithfulness(answer: str, context: str, claim_threshold: float = 0.5) -> float:
    """Fraction of answer claims supported by the retrieved context.

    Each sentence is treated as a claim; a claim is supported when at least
    ``claim_threshold`` of its content tokens appear in the context.
    """
    claims = _sentences(answer)
    if not claims:
        return 0.0
    context_tokens = set(tokenize(context))
    supported = sum(
        1 for claim in claims
        if _overlap_ratio(set(tokenize(claim)), context_tokens) >= claim_threshold
    )
    return round(supported / len(claims), 4)


def hallucination_rate(answer: str, context: str) -> float:
    """Fraction of answer claims NOT supported by context (1 - faithfulness)."""
    return round(1.0 - faithfulness(answer, context), 4)


def answer_relevancy(answer: str, question: str, expected: str = "") -> float:
    """How well the answer addresses the question (and expected answer)."""
    answer_tokens = set(tokenize(answer))
    target = set(tokenize(question)) | set(tokenize(expected))
    if not target:
        return 0.0
    return round(len(answer_tokens & target) / len(target), 4)


@dataclass(frozen=True)
class RetrievalScores:
    precision: float
    recall: float
    hit: bool


def context_precision_recall(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> RetrievalScores:
    """Context precision/recall against golden relevant document ids."""
    retrieved = list(dict.fromkeys(retrieved_doc_ids))
    relevant = set(relevant_doc_ids)
    if not retrieved or not relevant:
        return RetrievalScores(0.0, 0.0, False)
    hits = sum(1 for doc_id in retrieved if doc_id in relevant)
    return RetrievalScores(
        precision=round(hits / len(retrieved), 4),
        recall=round(hits / len(relevant), 4),
        hit=hits > 0,
    )
