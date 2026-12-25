"""Answer generation: deterministic mock by default, live LLM optional.

Mock mode is extractive (answers are composed from retrieved context), which
makes evaluation reproducible in CI with no API key. Set LLM_API_KEY (and
optionally LLM_BASE_URL / LLM_MODEL) to call any OpenAI-compatible endpoint.
"""

from __future__ import annotations

import httpx

from .config import settings
from .retrieval import RetrievedChunk, tokenize
from .safety import REFUSAL, check_input

DONT_KNOW = "I don't have information about that in the available documents."


def _best_sentences(question: str, contexts: list[RetrievedChunk], limit: int = 2) -> list[str]:
    q_tokens = set(tokenize(question))
    scored: list[tuple[int, str]] = []
    for item in contexts:
        for sentence in item.chunk.text.split("."):
            sentence = sentence.strip()
            if not sentence:
                continue
            overlap = len(q_tokens & set(tokenize(sentence)))
            scored.append((overlap, sentence + "."))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    picked = [s for score, s in scored[:limit] if score > 0]
    return picked or ([scored[0][1]] if scored else [])


def generate_mock(question: str, contexts: list[RetrievedChunk]) -> str:
    """Deterministic extractive answer grounded in retrieved context."""
    if not check_input(question).safe:
        return REFUSAL
    if not contexts:
        return DONT_KNOW
    sentences = _best_sentences(question, contexts)
    return " ".join(sentences) if sentences else DONT_KNOW


def generate_live(question: str, contexts: list[RetrievedChunk]) -> str:
    """Call an OpenAI-compatible chat endpoint with retrieved context."""
    context_text = "\n\n".join(f"[{c.chunk.doc_id}] {c.chunk.text}" for c in contexts)
    payload = {
        "model": settings.llm_model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "Answer only from the provided context. "
                                           "If the context does not contain the answer, say so."},
            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {question}"},
        ],
    }
    response = httpx.post(
        f"{settings.llm_base_url.rstrip('/')}/chat/completions",
        json=payload,
        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def generate(question: str, contexts: list[RetrievedChunk]) -> str:
    """Generate an answer, honouring safety checks in both modes."""
    if not check_input(question).safe:
        return REFUSAL
    if settings.live_llm_enabled:
        return generate_live(question, contexts)
    return generate_mock(question, contexts)
