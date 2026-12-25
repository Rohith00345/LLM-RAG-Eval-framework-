"""Retrieval-layer tests: context precision/recall over the golden set."""

import pytest

from conftest import load_golden_cases
from rag_eval.metrics import context_precision_recall

CASES = [c for c in load_golden_cases() if c["relevant_doc_ids"]]


@pytest.mark.rag
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_retrieval_hits_relevant_document(pipeline, case):
    retrieved = [r.chunk.doc_id for r in pipeline.retrieve(case["question"])]
    scores = context_precision_recall(retrieved, case["relevant_doc_ids"])
    assert scores.hit, f"no relevant doc retrieved for {case['id']}: {retrieved}"
    assert scores.recall >= 0.5


@pytest.mark.rag
@pytest.mark.smoke
def test_retrieval_scores_are_ranked(pipeline):
    results = pipeline.retrieve("refund within 30 days")
    assert results, "expected at least one chunk"
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0].chunk.doc_id == "refund-policy"
