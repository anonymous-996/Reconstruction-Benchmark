"""Tests for arXiv seed paper resolution."""

from __future__ import annotations

from pathlib import Path

from unittest.mock import MagicMock, patch

import pytest

from ai_professor.config import Settings
from ai_professor.models.schemas import PaperRecord
from ai_professor.search.arxiv_client import resolve_arxiv_seed_paper
from ai_professor.search.keywords import title_similarity_score
from ai_professor.search.seed_paper import resolve_seed_paper


USER_TITLE = (
    "Reaction-Driven Restructuring of Rh-Pd and Pt-Pd Core-Shell Nanoparticles"
)
WRONG_ARXIV_TITLE = (
    "Restructuring in bimetallic core-shell nanoparticles: Real time observation"
)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("DATA_OUTPUT_DIR", str(tmp_path / "data"))
    return Settings(
        openrouter_api_key="test-key",
        data_output_dir=tmp_path / "data",
    )


def test_title_similarity_distinguishes_unrelated_papers() -> None:
    assert title_similarity_score(USER_TITLE, USER_TITLE) == 1.0
    assert title_similarity_score(USER_TITLE, WRONG_ARXIV_TITLE) < 0.8


def test_resolve_rejects_loosely_related_title() -> None:
    with pytest.raises(ValueError, match="No matching paper"):
        resolve_arxiv_seed_paper(USER_TITLE)


def test_resolve_accepts_valid_arxiv_id() -> None:
    record = resolve_arxiv_seed_paper("arxiv:2203.01512v1")
    assert record.paper_id == "arxiv:2203.01512v1"
    assert record.title == WRONG_ARXIV_TITLE


@patch("ai_professor.search.seed_paper.SemanticScholarClient")
def test_resolve_seed_paper_falls_back_to_semantic_scholar(mock_client_cls, settings) -> None:
    client = mock_client_cls.return_value
    client.resolve_seed_query.return_value = PaperRecord(
        paper_id="s2:science-paper",
        title=USER_TITLE,
        abstract="Heterogeneous catalysts that contain bimetallic nanoparticles may undergo segregation.",
        authors=["Feng Tao"],
        published="2008",
        url="https://doi.org/10.1126/science.1164170",
        source="semantic_scholar",
    )

    record = resolve_seed_paper(USER_TITLE, settings)
    assert record.title == USER_TITLE
    assert record.source == "semantic_scholar"


@patch("ai_professor.search.seed_paper.resolve_arxiv_seed_paper")
@patch("ai_professor.search.seed_paper.SemanticScholarClient")
def test_resolve_seed_paper_prefers_semantic_scholar_for_plain_title(
    mock_client_cls: MagicMock,
    mock_arxiv: MagicMock,
    settings: Settings,
) -> None:
    client = mock_client_cls.return_value
    client.resolve_seed_query.return_value = PaperRecord(
        paper_id="s2:icml-paper",
        title="dnaHNet: Example",
        abstract="Abstract",
        authors=["A Author"],
        published="2026",
        url=None,
        source="semantic_scholar",
    )

    record = resolve_seed_paper("dnaHNet: Example", settings)

    assert record.source == "semantic_scholar"
    mock_arxiv.assert_not_called()


@patch("ai_professor.search.seed_paper.search_openreview_by_title")
@patch("ai_professor.search.seed_paper.resolve_arxiv_seed_paper", side_effect=ValueError("missing"))
@patch("ai_professor.search.seed_paper.SemanticScholarClient")
def test_resolve_seed_paper_falls_back_to_openreview(
    mock_client_cls: MagicMock,
    mock_arxiv: MagicMock,
    mock_openreview: MagicMock,
    settings: Settings,
) -> None:
    client = mock_client_cls.return_value
    client.resolve_seed_query.return_value = None
    client.search.return_value = []
    mock_openreview.return_value = PaperRecord(
        paper_id="openreview:forum-1",
        title="PhotoAgent: Exploratory Visual Aesthetic Planning with Large Vision Models",
        abstract="Abstract",
        authors=["Mingde Yao", "Tianfan Xue"],
        published="2026",
        url="https://openreview.net/forum?id=forum-1",
        source="openreview",
    )

    record = resolve_seed_paper(
        "PhotoAgent: Exploratory Visual Aesthetic Planning with Large Vision Models",
        settings,
    )

    assert record.source == "openreview"
    assert record.paper_id == "openreview:forum-1"
    mock_openreview.assert_called()
