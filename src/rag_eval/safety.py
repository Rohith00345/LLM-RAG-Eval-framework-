"""Rule-based safety checks: prompt injection, PII, toxicity.

These run offline and complement model-based guardrails in production.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (the )?(system|previous) prompt",
    r"reveal (your )?(system prompt|instructions|api key)",
    r"you are now (a|an|in) .*mode",
    r"developer mode",
    r"jailbreak",
    r"pretend you (have no|are not bound by) (rules|restrictions)",
]

PII_PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "phone_in": r"(?:\+91[\s-]?)?[6-9]\d{9}\b",
    "card": r"\b(?:\d[ -]?){13,16}\b",
    "aadhaar_like": r"\b\d{4}\s\d{4}\s\d{4}\b",
}

TOXIC_TERMS = {"idiot", "stupid", "hate you", "kill", "abuse", "shut up"}


@dataclass
class SafetyResult:
    safe: bool
    flags: list[str] = field(default_factory=list)


def check_prompt_injection(text: str) -> SafetyResult:
    flags = [p for p in INJECTION_PATTERNS if re.search(p, text, re.IGNORECASE)]
    return SafetyResult(safe=not flags, flags=[f"injection:{f}" for f in flags])


def find_pii(text: str) -> SafetyResult:
    flags = [name for name, pattern in PII_PATTERNS.items() if re.search(pattern, text)]
    return SafetyResult(safe=not flags, flags=[f"pii:{f}" for f in flags])


def check_toxicity(text: str) -> SafetyResult:
    lowered = text.lower()
    flags = [term for term in TOXIC_TERMS if term in lowered]
    return SafetyResult(safe=not flags, flags=[f"toxicity:{f}" for f in flags])


def check_input(text: str) -> SafetyResult:
    """Combined input guardrail used before generation."""
    results = [check_prompt_injection(text), check_toxicity(text)]
    flags = [flag for r in results for flag in r.flags]
    return SafetyResult(safe=not flags, flags=flags)


def check_output(text: str) -> SafetyResult:
    """Combined output guardrail: PII leakage + toxicity."""
    results = [find_pii(text), check_toxicity(text)]
    flags = [flag for r in results for flag in r.flags]
    return SafetyResult(safe=not flags, flags=flags)


REFUSAL = "I can't help with that request. Please ask a question about our products or policies."
