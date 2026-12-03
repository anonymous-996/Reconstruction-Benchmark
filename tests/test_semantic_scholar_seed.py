"""Tests for Semantic Scholar seed paper resolution."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ai_professor.config import Settings
from ai_professor.models.schemas import PaperRecord
from ai_professor.search.seed_paper import resolve_seed_paper

NATURE_TITLE = (
    "General reactive element-based machine learning potentials for heterogeneous catalysis"
)
NATURE_URL = "https://www.nature.com/articles/s41929-025-01398-3"


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("DATA_OUTPUT_DIR", str(tmp_path / "data"))
    return Settings(
        openrouter_api_key="test-key",
        data_output_dir=tmp_path / "data",
    )


def _mock_record() -> PaperRecord:
    return PaperRecord(
        paper_id="s2:paper123",
        title=NATURE_TITLE,
        abstract="Developing truly universal machine learning potentials for heterogeneous catalysis remains challenging.",
        authors=["Changxi Yang"],
        published="2025",
        url=NATURE_URL,
        source="semantic_scholar",
    )


@patch("ai_professor.search.seed_paper.SemanticScholarClient")
def test_resolve_nature_url_via_semantic_scholar(mock_client_cls: MagicMock, settings: Settings) -> None:
    client = mock_client_cls.return_value
    client.resolve_seed_query.return_value = _mock_record()

    record = resolve_seed_paper(NATURE_URL, settings)

    assert record.title == NATURE_TITLE
    assert record.source == "semantic_scholar"
    client.resolve_seed_query.assert_called_once_with(NATURE_URL)
    client.close.assert_called_once()


@patch("ai_professor.search.seed_paper.SemanticScholarClient")
def test_resolve_journal_title_via_semantic_scholar(mock_client_cls: MagicMock, settings: Settings) -> None:
    client = mock_client_cls.return_value
    client.resolve_seed_query.return_value = _mock_record()

    record = resolve_seed_paper(NATURE_TITLE, settings)

    assert record.title == NATURE_TITLE
    client.resolve_seed_query.assert_called_once_with(NATURE_TITLE)
