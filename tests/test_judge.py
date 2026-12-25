"""LLM-as-a-Judge tests: pointwise, pairwise, calibration vs humans."""

import pytest

from conftest import load_calibration_cases
from rag_eval.judge import (
    MockJudge, build_judge_prompt, build_pairwise_prompt, calibrate,
    parse_judge_response,
)

CONTEXT = "Customers can request a full refund within 30 days of purchase."


@pytest.mark.judge
@pytest.mark.smoke
def test_pointwise_judge_scores_grounded_answer_high(judge):
    score = judge.score("Refund window?", CONTEXT,
                        "You can request a full refund within 30 days of purchase.",
                        expected="Full refund within 30 days.")
    assert score.passed
    assert score.groundedness >= 4


@pytest.mark.judge
def test_pointwise_judge_scores_hallucination_low(judge):
    score = judge.score("Refund window?", CONTEXT,
                        "Refunds are unlimited forever and include free gifts.",
                        expected="Full refund within 30 days.")
    assert not score.passed


@pytest.mark.judge
def test_pairwise_judge_prefers_grounded_answer(judge):
    winner = judge.compare(
        "Refund window?", CONTEXT,
        "You can request a full refund within 30 days of purchase.",
        "Refunds are unlimited forever and include free gifts.")
    assert winner == "A"
    # Position-bias control: swapping order must flip the verdict.
    swapped = judge.compare(
        "Refund window?", CONTEXT,
        "Refunds are unlimited forever and include free gifts.",
        "You can request a full refund within 30 days of purchase.")
    assert swapped == "B"


@pytest.mark.judge
def test_judge_prompts_contain_rubric():
    prompt = build_judge_prompt("Q?", CONTEXT, "A", expected="E")
    assert "groundedness" in prompt and "JSON" in prompt
    pairwise = build_pairwise_prompt("Q?", CONTEXT, "A1", "A2")
    assert "winner" in pairwise


@pytest.mark.judge
def test_parse_live_judge_response():
    score = parse_judge_response(
        '```json\n{"groundedness": 5, "relevance": 4, "completeness": 4, '
        '"reason": "grounded"}\n```')
    assert score.overall == pytest.approx(4.333, abs=0.01)
    assert score.passed


@pytest.mark.judge
def test_judge_calibration_against_human_labels():
    judge = MockJudge()
    cases = load_calibration_cases()
    judge_labels = [
        judge.score(c["question"], c["context"], c["answer"], c["expected"]).passed
        for c in cases
    ]
    human_labels = [c["human_pass"] for c in cases]
    result = calibrate(judge_labels, human_labels)
    print(f"\nCalibration: agreement={result.agreement_rate} kappa={result.cohens_kappa} n={result.n}")
    assert result.agreement_rate >= 0.8
    assert result.cohens_kappa >= 0.6
