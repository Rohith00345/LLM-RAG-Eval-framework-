"""End-to-end RAG pipeline: retrieve -> generate -> cite."""

from __future__ import annotations

from dataclasses import dataclass, field

from .generator import generate
from .retrieval import RetrievedChunk, TfidfRetriever
from .safety import check_output


@dataclass
class RagAnswer:
    question: str
    answer: str
    contexts: list[RetrievedChunk] = field(default_factory=list)

    @property
    def citations(self) -> list[str]:
        return sorted({c.chunk.doc_id for c in self.contexts})

    @property
    def context_text(self) -> str:
        return "\n".join(c.chunk.text for c in self.contexts)


class RagPipeline:
    """Small, testable RAG pipeline used by the API, UI and eval suite."""

    def __init__(self, retriever: TfidfRetriever | None = None, top_k: int = 3) -> None:
        self.retriever = retriever or TfidfRetriever()
        self.top_k = top_k

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        return self.retriever.retrieve(question, top_k=top_k or self.top_k)

    def ask(self, question: str) -> RagAnswer:
        contexts = self.retrieve(question)
        answer = generate(question, contexts)
        if not check_output(answer).safe:
            answer = "I can't share that information."
        return RagAnswer(question=question, answer=answer, contexts=contexts)
