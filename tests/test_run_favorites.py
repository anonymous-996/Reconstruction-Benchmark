"""Web API tests for persisted run favorites."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from ai_professor.jobs import manager as manager_module
from ai_professor.web.app import app


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path) -> TestClient:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("LOG_OUTPUT_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(
        "ai_professor.web.app._get_openrouter_catalog",
        AsyncMock(return_value=([], set())),
    )
    manager_module._manager = None
    return TestClient(app)


def test_get_run_favorites_defaults_to_empty(client: TestClient) -> None:
    response = client.get("/api/preferences/run-favorites")
    assert response.status_code == 200
    assert response.json() == {"favorites": []}


def test_set_and_get_run_favorites(client: TestClient) -> None:
    favorites = ["run-a", "run-b"]
    put_response = client.put(
        "/api/preferences/run-favorites",
        json={"favorites": favorites},
    )
    assert put_response.status_code == 200
    assert put_response.json() == {"favorites": favorites}

    get_response = client.get("/api/preferences/run-favorites")
    assert get_response.status_code == 200
    assert get_response.json() == {"favorites": favorites}


def test_run_favorites_persist_across_requests(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    client.put(
        "/api/preferences/run-favorites",
        json={"favorites": ["run-1"]},
    )

    manager_module._manager = None
    monkeypatch.setenv("LOG_OUTPUT_DIR", str(tmp_path / "logs"))
    fresh_client = TestClient(app)

    response = fresh_client.get("/api/preferences/run-favorites")
    assert response.status_code == 200
    assert response.json() == {"favorites": ["run-1"]}
