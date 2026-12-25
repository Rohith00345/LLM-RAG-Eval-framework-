"""Runtime configuration, driven by environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Settings for the demo RAG app and evaluation gates."""

    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    faithfulness_threshold: float = float(os.getenv("FAITHFULNESS_THRESHOLD", "0.70"))
    relevancy_threshold: float = float(os.getenv("RELEVANCY_THRESHOLD", "0.50"))
    context_recall_threshold: float = float(os.getenv("CONTEXT_RECALL_THRESHOLD", "0.60"))

    @property
    def live_llm_enabled(self) -> bool:
        """True only when an API key is configured; otherwise mock mode."""
        return bool(self.llm_api_key)


settings = Settings()
