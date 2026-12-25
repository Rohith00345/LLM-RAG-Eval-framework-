"""FastAPI demo app: health, retrieve, chat endpoints + chat UI page."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .pipeline import RagPipeline

app = FastAPI(title="FlightPool-style RAG Demo", version="0.1.0")
pipeline = RagPipeline()


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class ChatResponse(BaseModel):
    question: str
    answer: str
    citations: list[str]
    contexts: list[dict]


class RetrieveResponse(BaseModel):
    query: str
    results: list[dict]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "rag-eval-demo"}


@app.get("/retrieve", response_model=RetrieveResponse)
def retrieve(query: str, top_k: int = 3) -> RetrieveResponse:
    results = pipeline.retrieve(query, top_k=top_k)
    return RetrieveResponse(query=query, results=[
        {"doc_id": r.chunk.doc_id, "title": r.chunk.title,
         "text": r.chunk.text, "score": r.score} for r in results
    ])


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    result = pipeline.ask(request.question)
    return ChatResponse(
        question=result.question,
        answer=result.answer,
        citations=result.citations,
        contexts=[{"doc_id": c.chunk.doc_id, "score": c.score} for c in result.contexts],
    )


CHAT_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>RAG Demo Chat</title>
<style>body{font-family:system-ui;max-width:640px;margin:40px auto;padding:0 16px}
#answer{white-space:pre-wrap;background:#f4f7fb;border-radius:12px;padding:16px;margin-top:16px}
input{width:75%;padding:10px}button{padding:10px 16px}</style></head>
<body><h1>RAG Demo Chat</h1>
<label for="q">Ask a question</label>
<input id="q" data-testid="question-input" placeholder="What is the refund policy?">
<button id="send" data-testid="send-button">Send</button>
<div id="answer" data-testid="answer"></div>
<div id="citations" data-testid="citations"></div>
<script>
document.getElementById('send').addEventListener('click', async () => {
  const question = document.getElementById('q').value;
  const res = await fetch('/chat', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({question})});
  const data = await res.json();
  document.getElementById('answer').textContent = data.answer;
  document.getElementById('citations').textContent =
    data.citations.length ? 'Sources: ' + data.citations.join(', ') : '';
});
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return CHAT_PAGE
