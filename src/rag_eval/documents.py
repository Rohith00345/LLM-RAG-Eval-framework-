"""Sample knowledge-base documents and chunking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str


SAMPLE_DOCUMENTS: list[Document] = [
    Document("refund-policy", "Refund Policy",
             "Customers can request a full refund within 30 days of purchase. "
             "Refunds are processed to the original payment method within 5 to 7 business days. "
             "Digital products are refundable only if they have not been downloaded."),
    Document("shipping-policy", "Shipping Policy",
             "Standard shipping takes 3 to 5 business days and is free for orders above 999 rupees. "
             "Express shipping takes 1 to 2 business days and costs 199 rupees. "
             "Orders placed before 2 PM are dispatched the same day."),
    Document("warranty-policy", "Warranty Policy",
             "All electronics include a 1 year warranty covering manufacturing defects. "
             "The warranty does not cover accidental damage or water damage. "
             "Extended warranty plans are available for 2 or 3 years."),
    Document("account-security", "Account Security",
             "Enable two factor authentication to protect your account. "
             "Passwords must be at least 12 characters and include a number and a symbol. "
             "We never ask for your password by email or phone."),
    Document("pricing-plans", "Pricing Plans",
             "The Starter plan costs 499 rupees per month and includes 1000 API calls. "
             "The Pro plan costs 1499 rupees per month and includes 50000 API calls and priority support. "
             "Enterprise pricing is custom and includes a dedicated account manager."),
    Document("support-hours", "Support Hours",
             "Customer support is available Monday to Friday from 9 AM to 6 PM IST. "
             "Priority support for Pro customers is available 24 hours a day. "
             "Average first response time is under 4 business hours."),
]


def chunk_document(doc: Document, max_chars: int = 280) -> list[Chunk]:
    """Split a document into sentence-aware chunks."""
    sentences = [s.strip() for s in doc.text.split(".") if s.strip()]
    chunks: list[Chunk] = []
    current = ""
    for sentence in sentences:
        piece = sentence + "."
        if current and len(current) + len(piece) + 1 > max_chars:
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, doc.title, current))
            current = piece
        else:
            current = f"{current} {piece}".strip()
    if current:
        chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, doc.title, current))
    return chunks


def build_chunks(documents: list[Document] | None = None) -> list[Chunk]:
    """Chunk every document in the knowledge base."""
    docs = documents if documents is not None else SAMPLE_DOCUMENTS
    return [chunk for doc in docs for chunk in chunk_document(doc)]
