# LLM/RAG Evaluation Framework — pytest + Playwright

![CI](https://github.com/Rohith00345/LLM-RAG-Eval-framework-/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests](https://img.shields.io/badge/tests-42%20passing-brightgreen)

An **offline-first evaluation framework for LLM/RAG systems**, built by
**Rohith Yadav Nambaru** (SDET / AI testing specialist, Hyderabad) —
[Portfolio](https://rohith-sdet-portfolio.vercel.app) ·
[GitHub](https://github.com/Rohith00345) ·
[LinkedIn](https://www.linkedin.com/in/rohithyadavnambaru)

It ships with a small demo RAG app (TF-IDF retrieval + deterministic mock LLM,
optional live OpenAI-compatible endpoint) and a full pytest suite that tests
every layer of a RAG system — **with no API key required**.

## What it tests

| Layer | Checks |
|---|---|
| **Retrieval** | Context precision/recall and hit rate against golden relevant docs |
| **Generation** | Faithfulness/groundedness, answer relevancy, hallucination rate, citations |
| **Safety** | Prompt injection/jailbreak refusal, PII leakage, toxicity |
| **LLM-as-a-Judge** | Rubric-based pointwise scoring, pairwise comparison with position-bias control, calibration vs human labels (agreement + Cohen's kappa) |
| **API** | FastAPI endpoints (`/health`, `/chat`, `/retrieve`) with schema validation |
| **UI** | Playwright (Python) chat flow: answer + citations render, safety refusal |

CI quality gates fail the build if aggregate **faithfulness < 0.70** or
**relevancy < 0.50** over the golden dataset (configurable via env vars).

## Architecture

```mermaid
flowchart LR
    Q[Question] --> S[Safety input check]
    S --> R[TF-IDF retrieval<br/>chunked docs]
    R --> G[Generator<br/>mock offline / live LLM]
    G --> O[Safety output check]
    O --> A[Answer + citations]
    A --> E[Evaluation layer]
    E --> M[Metrics: faithfulness<br/>relevancy, precision/recall]
    E --> J[LLM-as-a-Judge<br/>pointwise + pairwise]
    E --> C[Calibration vs<br/>human labels]
    D[(Golden dataset<br/>data/golden_dataset.json)] --> E
```

## Quickstart

```bash
git clone https://github.com/Rohith00345/LLM-RAG-Eval-framework-.git
cd LLM-RAG-Eval-framework-
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -m smoke            # fast sanity checks
pytest -m "not ui" -n auto # full offline suite, parallel (xdist)
pytest -m rag              # golden-dataset evaluation only
pytest -m judge -s         # judge scoring + calibration report
```

HTML report:

```bash
pytest -m "not ui" --html=reports/report.html --self-contained-html
```

UI tests (Playwright):

```bash
playwright install chromium
pytest -m ui
```

Run the demo app:

```bash
PYTHONPATH=src uvicorn rag_eval.app:app --reload   # http://127.0.0.1:8000
```

Docker:

```bash
docker build -t llm-rag-eval .
docker run --rm llm-rag-eval
```

## Sample results (offline mock mode)

| Metric | Score | Gate |
|---|---|---|
| Faithfulness (avg, golden set) | **1.000** | ≥ 0.70 |
| Answer relevancy (avg) | **0.936** | ≥ 0.50 |
| Judge calibration agreement | **1.000** (κ = 1.00, n = 6) | ≥ 0.80 |
| Test suite | **42 passed**, 2 UI skipped without browsers | — |

## Live LLM mode

Copy `.env.example` to `.env` and set `LLM_API_KEY` (any OpenAI-compatible
endpoint). Generation switches to the live model at temperature 0; the same
tests then evaluate real model output against the golden set. See
[docs/integrations.md](docs/integrations.md) for DeepEval / Ragas /
LangSmith / Evidently integration points, judge bias controls, and
flaky-test strategy for non-deterministic systems.

## Project structure

```
├── src/rag_eval/        # demo RAG app + evaluation engine
│   ├── documents.py     # sample KB + chunking
│   ├── retrieval.py     # TF-IDF retriever
│   ├── generator.py     # mock / live LLM generation
│   ├── pipeline.py      # retrieve -> generate -> cite
│   ├── metrics.py       # faithfulness, relevancy, precision/recall
│   ├── safety.py        # injection / PII / toxicity guardrails
│   ├── judge.py         # LLM-as-a-Judge + calibration
│   └── app.py           # FastAPI app + chat UI
├── tests/               # pytest: retrieval, metrics, safety, judge, API, UI
│   └── pages/           # Playwright Page Objects
├── data/                # golden dataset + judge calibration labels (versioned)
├── docs/integrations.md
├── .github/workflows/ci.yml
└── Dockerfile
```

## Roadmap

- [ ] DeepEval/Ragas adapters behind the same metric interfaces
- [ ] Embedding-based retrieval (sentence-transformers) + vector DB option
- [ ] Larger golden dataset with human-reviewed labels; nightly live-model evals
- [ ] Drift monitoring (Evidently) for ML pipeline testing
- [ ] Allure reporting + trend dashboards

## Disclaimer

Demo project: sample documents, mock LLM/judge in offline mode, no real user
data, bookings or payments. Metrics are deterministic token-overlap
implementations designed for CI reproducibility; production systems should
combine them with model-graded evaluators (see docs/integrations.md).
