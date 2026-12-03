"""Tests for temporal filtering in SearchAgent."""

from datetime import date
from unittest.mock import patch

from ai_professor.config import Settings
from ai_professor.models.schemas import PaperRecord, ResearchIdea
from ai_professor.search.agent import SearchAgent


def _settings() -> Settings:
    return Settings(
        OPENROUTER_API_KEY="test-key",
        SEMANTIC_SCHOLAR_ENABLED=False,
    )


def _record(paper_id: str, published: str | None) -> PaperRecord:
    return PaperRecord(
        paper_id=paper_id,
        title=paper_id,
        abstract="test abstract",
        published=published,
        source="arxiv",
    )


def test_search_agent_filters_pre_cutoff_literature() -> None:
    agent = SearchAgent(_settings(), literature_cutoff=date(2023, 6, 1))
    records = [
        _record("old", "2022"),
        _record("boundary", "2023-06-01"),
        _record("new", "2024"),
        _record("unknown", None),
    ]
    filtered = agent._apply_temporal_filters(records, published_after=None, published_before=None)
    assert [record.paper_id for record in filtered] == ["old"]


def test_search_agent_filters_post_cutoff_window() -> None:
    agent = SearchAgent(_settings())
    records = [
        _record("before", "2023-05-01"),
        _record("inside", "2024-01-01"),
        _record("after", "2026-01-01"),
    ]
    filtered = agent._apply_temporal_filters(
        records,
        published_after=date(2023, 6, 1),
        published_before=date(2025, 12, 31),
    )
    assert [record.paper_id for record in filtered] == ["inside"]


@patch("ai_professor.search.agent.search_arxiv")
def test_find_future_papers_uses_post_cutoff_filter(mock_search_arxiv) -> None:
    mock_search_arxiv.return_value = [
        _record("future", "2023-06-15"),
        _record("past", "2022"),
    ]
    agent = SearchAgent(_settings())
    papers = agent.find_future_papers(
        ResearchIdea(
            title="Future idea",
            summary="summary",
            problem_gap="",
            proposed_approach="",
            expected_contribution="",
        ),
        cutoff=date(2023, 6, 1),
        window_days=30,
    )
    assert [paper.paper_id for paper in papers] == ["future"]
