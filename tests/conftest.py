"""Shared fixtures: pipeline, golden dataset, API client, judge."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_eval.app import app
from rag_eval.judge import MockJudge
from rag_eval.pipeline import RagPipeline

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_golden_cases() -> list[dict]:
    data = json.loads((DATA_DIR / "golden_dataset.json").read_text(encoding="utf-8"))
    return data["cases"]


def load_calibration_cases() -> list[dict]:
    data = json.loads((DATA_DIR / "judge_calibration.json").read_text(encoding="utf-8"))
    return data["cases"]


@pytest.fixture(scope="session")
def pipeline() -> RagPipeline:
    return RagPipeline()


@pytest.fixture(scope="session")
def golden_cases() -> list[dict]:
    return load_golden_cases()


@pytest.fixture(scope="session")
def judge() -> MockJudge:
    return MockJudge()


@pytest.fixture(scope="session")
def api_client() -> TestClient:
    return TestClient(app)
