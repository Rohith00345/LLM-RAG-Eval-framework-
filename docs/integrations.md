# Production integrations

The core suite is deliberately dependency-light and runs offline with a
deterministic mock LLM + mock judge, so CI is fast, free and reproducible.
In production, plug in specialist evaluators behind the same interfaces:

| Tool | Where it plugs in | What it adds |
|---|---|---|
| **DeepEval** | Replace/augment `metrics.py` functions with DeepEval metrics (`FaithfulnessMetric`, `AnswerRelevancyMetric`, `ContextualPrecisionMetric`) inside the same parametrized tests | Model-graded metrics, pytest-native reporting |
| **Ragas** | Score the golden dataset offline/nightly with `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall` | Research-grade RAG metrics, dataset analytics |
| **LangSmith / Arize Phoenix** | Wrap `RagPipeline.ask` with tracing; push golden cases as datasets; run evaluators on traces | Production observability, regression tracking over time |
| **Evidently AI** | Add a data/model drift job for ML pipelines (feature drift, prediction drift) | ML monitoring beyond LLM evals |
| **promptfoo** | Red-team prompt sets feeding `tests/test_safety.py` categories | Adversarial/jailbreak coverage at scale |

## Live LLM mode

Set `LLM_API_KEY` (any OpenAI-compatible endpoint via `LLM_BASE_URL` /
`LLM_MODEL`). Generation switches from the extractive mock to the live model
at temperature 0. Judge prompts from `judge.build_judge_prompt` /
`build_pairwise_prompt` can be sent to a judge model and parsed with
`parse_judge_response`.

## Judge bias controls

- Pointwise rubric with explicit criteria; ignore length/style.
- Pairwise judging in **both orders** (position-bias control) — see
  `test_pairwise_judge_prefers_grounded_answer`.
- Calibrate against human labels (`data/judge_calibration.json`): track
  agreement rate and Cohen's kappa; re-calibrate when prompts/models change.
- Sample judge calls in CI (cost control); full judging nightly.

## Flaky / non-deterministic tests

- Offline suite is deterministic (mock LLM, temperature 0) — no retries needed.
- Live-mode evals: assert on **thresholds and aggregates**, never exact strings;
  use statistical assertions over the golden set, cache judge responses, and
  quarantine genuinely flaky cases with a marker instead of silent retries.
