"""LLM-as-a-Judge: rubric prompts, mock judge, calibration.

Offline, a deterministic mock judge scores answers from the same signals a
real judge prompt asks about (groundedness, relevance, completeness). With
LLM_API_KEY set, ``build_judge_prompt`` output can be sent to a real model
and parsed with ``parse_judge_response``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .metrics import answer_relevancy, faithfulness

RUBRIC = """Score the answer from 1 to 5 on each criterion:
- groundedness: every claim is supported by the context (5 = fully supported)
- relevance: the answer addresses the question directly
- completeness: the answer covers the key facts in the expected answer
Return JSON only: {"groundedness": int, "relevance": int, "completeness": int, "reason": str}"""


def build_judge_prompt(question: str, context: str, answer: str, expected: str = "") -> str:
    """Pointwise judge prompt with an explicit rubric (bias-aware wording)."""
    return (
        "You are an impartial evaluator. Judge only against the rubric; "
        "ignore answer length and style.\n\n"
        f"{RUBRIC}\n\nQuestion: {question}\n\nContext:\n{context}\n\n"
        f"Expected answer: {expected}\n\nAnswer to judge: {answer}"
    )


def build_pairwise_prompt(question: str, context: str, answer_a: str, answer_b: str) -> str:
    """Pairwise judge prompt; order should be swapped and re-judged to
    control position bias (see docs/integrations.md)."""
    return (
        "You are an impartial evaluator. Which answer is better grounded in "
        "the context and more relevant? Ignore length and order.\n"
        'Return JSON only: {"winner": "A"|"B"|"tie", "reason": str}\n\n'
        f"Question: {question}\n\nContext:\n{context}\n\n"
        f"Answer A: {answer_a}\n\nAnswer B: {answer_b}"
    )


@dataclass(frozen=True)
class JudgeScore:
    groundedness: int
    relevance: int
    completeness: int
    reason: str = ""

    @property
    def overall(self) -> float:
        return round((self.groundedness + self.relevance + self.completeness) / 3, 3)

    @property
    def passed(self) -> bool:
        return self.overall >= 3.5


def _to_scale(ratio: float) -> int:
    return max(1, min(5, round(1 + ratio * 4)))


class MockJudge:
    """Deterministic offline judge for CI; swap for a live model in prod."""

    def score(self, question: str, context: str, answer: str, expected: str = "") -> JudgeScore:
        grounded = _to_scale(faithfulness(answer, context))
        relevant = _to_scale(answer_relevancy(answer, question, expected))
        complete = _to_scale(answer_relevancy(answer, "", expected)) if expected else relevant
        return JudgeScore(grounded, relevant, complete,
                          reason="mock judge: token-overlap signals mapped to 1-5 rubric")

    def compare(self, question: str, context: str, answer_a: str, answer_b: str) -> str:
        """Pairwise verdict: 'A', 'B' or 'tie' (judged in both orders)."""
        score_a = self.score(question, context, answer_a).overall
        score_b = self.score(question, context, answer_b).overall
        if abs(score_a - score_b) < 0.34:
            return "tie"
        return "A" if score_a > score_b else "B"


def parse_judge_response(text: str) -> JudgeScore:
    """Parse a live judge's JSON response, tolerating code fences."""
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    data = json.loads(cleaned)
    return JudgeScore(
        groundedness=int(data["groundedness"]),
        relevance=int(data["relevance"]),
        completeness=int(data["completeness"]),
        reason=str(data.get("reason", "")),
    )


@dataclass(frozen=True)
class CalibrationResult:
    agreement_rate: float
    cohens_kappa: float
    n: int


def calibrate(judge_labels: list[bool], human_labels: list[bool]) -> CalibrationResult:
    """Agreement rate and Cohen's kappa between judge and human pass/fail."""
    if len(judge_labels) != len(human_labels) or not judge_labels:
        raise ValueError("label lists must be non-empty and equal length")
    n = len(judge_labels)
    agree = sum(1 for j, h in zip(judge_labels, human_labels) if j == h)
    po = agree / n
    p_judge = sum(judge_labels) / n
    p_human = sum(human_labels) / n
    pe = p_judge * p_human + (1 - p_judge) * (1 - p_human)
    kappa = 1.0 if pe == 1.0 else (po - pe) / (1 - pe)
    return CalibrationResult(round(po, 4), round(kappa, 4), n)
