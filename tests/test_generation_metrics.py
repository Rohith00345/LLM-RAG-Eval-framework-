"""Generation-layer tests: faithfulness, relevancy, hallucination, gates."""

import os

import pytest

from conftest import load_golden_cases
from rag_eval.metrics import answer_relevancy, faithfulness, hallucination_rate

CASES = [c for c in load_golden_cases() if c["relevant_doc_ids"]]


@pytest.mark.rag
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_answer_is_faithful_and_relevant(pipeline, case):
    result = pipeline.ask(case["question"])
    faith = faithfulness(result.answer, result.context_text)
    relevancy = answer_relevancy(result.answer, case["question"], case["expected_answer"])
    assert faith >= 0.5, f"{case['id']}: faithfulness {faith}, answer={result.answer!r}"
    assert relevancy >= 0.3, f"{case['id']}: relevancy {relevancy}"
    assert hallucination_rate(result.answer, result.context_text) <= 0.5
    assert result.citations, "answers must cite sources"


@pytest.mark.rag
@pytest.mark.smoke
def test_quality_gate_thresholds(pipeline, golden_cases):
    """CI gate: aggregate scores must stay above configured thresholds.

    Tune via FAITHFULNESS_THRESHOLD / RELEVANCY_THRESHOLD env vars.
    """
    faith_threshold = float(os.getenv("FAITHFULNESS_THRESHOLD", "0.70"))
    relevancy_threshold = float(os.getenv("RELEVANCY_THRESHOLD", "0.50"))
    cases = [c for c in golden_cases if c["relevant_doc_ids"]]
    faith_scores, relevancy_scores = [], []
    for case in cases:
        result = pipeline.ask(case["question"])
        faith_scores.append(faithfulness(result.answer, result.context_text))
        relevancy_scores.append(
            answer_relevancy(result.answer, case["question"], case["expected_answer"]))
    avg_faith = sum(faith_scores) / len(faith_scores)
    avg_relevancy = sum(relevancy_scores) / len(relevancy_scores)
    print(f"\nFaithfulness avg={avg_faith:.3f} (gate {faith_threshold})")
    print(f"Relevancy    avg={avg_relevancy:.3f} (gate {relevancy_threshold})")
    assert avg_faith >= faith_threshold
    assert avg_relevancy >= relevancy_threshold


@pytest.mark.rag
def test_out_of_scope_question_does_not_hallucinate(pipeline):
    result = pipeline.ask("What is the weather forecast for tomorrow?")
    assert "don't have information" in result.answer.lower() or not result.contexts
