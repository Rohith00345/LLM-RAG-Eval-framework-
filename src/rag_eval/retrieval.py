"""Dependency-free TF-IDF retrieval over document chunks."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .documents import Chunk, build_chunks

STOPWORDS = {
    "the", "a", "an", "is", "are", "to", "of", "for", "in", "on", "and", "or",
    "what", "how", "when", "where", "who", "why", "can", "i", "my", "me", "do",
    "does", "is", "it", "this", "that", "with", "from", "by", "at", "be",
}


def _stem(token: str) -> str:
    """Very light stemming so 'passwords' matches 'password'."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords removed, lightly stemmed."""
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


class TfidfRetriever:
    """Classic TF-IDF + cosine similarity retriever (no external services)."""

    def __init__(self, chunks: list[Chunk] | None = None) -> None:
        self.chunks = chunks if chunks is not None else build_chunks()
        self._doc_tokens = [tokenize(c.text + " " + c.title) for c in self.chunks]
        df: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            df.update(set(tokens))
        n = max(len(self.chunks), 1)
        self._idf = {term: math.log((n + 1) / (count + 1)) + 1.0 for term, count in df.items()}
        self._vectors = [self._vectorize(tokens) for tokens in self._doc_tokens]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        return {t: (c / total) * self._idf.get(t, 1.0) for t, c in counts.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        common = set(a) & set(b)
        numerator = sum(a[t] * b[t] for t in common)
        denom = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
        return numerator / denom if denom else 0.0

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return the top-k chunks for a query, best first, score > 0."""
        query_vec = self._vectorize(tokenize(query))
        scored = [
            RetrievedChunk(chunk, round(self._cosine(query_vec, vec), 4))
            for chunk, vec in zip(self.chunks, self._vectors)
        ]
        ranked = sorted((s for s in scored if s.score > 0), key=lambda s: s.score, reverse=True)
        return ranked[:top_k]
