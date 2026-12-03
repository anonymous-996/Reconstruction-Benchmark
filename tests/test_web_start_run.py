"""Web API tests for starting runs."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from ai_professor.search.arxiv_client import ArxivRateLimitError
from ai_professor.web.app import app

MODELS = [
    "deepseek/deepseek-v4-pro",
    "google/gemini-3.1-pro-preview",
    "openai/gpt-5.5",
    "anthropic/claude-opus-4.8",
]


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(
        "ai_professor.web.app._get_openrouter_catalog",
        AsyncMock(return_value=([], set(MODELS))),
    )
    return TestClient(app)


def test_start_run_returns_503_when_arxiv_rate_limited(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _rate_limited(_seed: str):
        raise ArxivRateLimitError(
            "ArXiv is temporarily rate-limited. Try again later or upload the PDF."
        )

    monkeypatch.setattr("ai_professor.web.app.resolve_seed_paper", _rate_limited)

    response = client.post(
        "/api/runs",
        json={"seed_papers": ["arxiv:2401.12345"], "models": MODELS},
    )

    assert response.status_code == 503
    assert "rate-limited" in response.json()["detail"].lower()


def test_import_seed_papers_csv(client: TestClient) -> None:
    content = b"Title\nPaper A\nPaper B\n"
    response = client.post(
        "/api/seed-papers/import-csv",
        files={"file": ("seeds.csv", content, "text/csv")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 2
    assert payload["titles"] == ["Paper A", "Paper B"]


def test_resolve_seed_papers_batch_streams_progress(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai_professor.models.schemas import PaperRecord

    def _fake_resolve(query: str, settings=None) -> PaperRecord:
        return PaperRecord(
            paper_id=f"id:{query}",
            title=f"Resolved {query}",
            abstract="",
            source="test",
        )

    monkeypatch.setattr("ai_professor.jobs.manager.resolve_seed_paper", _fake_resolve)

    with client.stream(
        "POST",
        "/api/seed-papers/resolve-batch",
        json={"seed_papers": ["Paper A", "Paper B"]},
    ) as response:
        assert response.status_code == 200
        body = response.read().decode()

    assert '"type": "progress"' in body
    assert '"type": "resolved"' in body
    assert '"type": "complete"' in body
    assert "Resolved Paper A" in body
    assert "Resolved Paper B" in body


def test_start_run_skips_resolution_when_titles_provided(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _should_not_run(*_args, **_kwargs):
        raise AssertionError("resolve_seed_paper should not be called when titles are pre-resolved")

    monkeypatch.setattr("ai_professor.jobs.manager.resolve_seed_paper", _should_not_run)

    response = client.post(
        "/api/runs",
        json={
            "input_mode": "reconstruction",
            "seed_papers": ["Paper A", "Paper B"],
            "seed_paper_titles": ["Resolved A", "Resolved B"],
            "models": MODELS,
            "judge_model_ids": ["anthropic/claude-opus-4.8"],
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "running"
