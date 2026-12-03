"""Tests for Semantic Scholar bibliography lookup ID selection."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from ai_professor.config import Settings
from ai_professor.models.schemas import PaperRecord
from ai_professor.search.semantic_scholar_client import SemanticScholarClient


def _settings() -> Settings:
    return Settings(openrouter_api_key="test-key")


def test_reference_lookup_ids_prefers_arxiv_for_arxiv_doi() -> None:
    record = PaperRecord(
        paper_id="doi:10.48550/arXiv.2602.10603",
        title="dnaHNet",
        abstract="",
        authors=[],
        published="2026",
        url=None,
        source="semantic_scholar",
    )
    ids = SemanticScholarClient._reference_lookup_ids_for_record(record)
    assert ids == ["ARXIV:2602.10603", "DOI:10.48550/arXiv.2602.10603"]


def test_reference_lookup_ids_strips_arxiv_version_suffix() -> None:
    record = PaperRecord(
        paper_id="arxiv:2602.10603v3",
        title="dnaHNet",
        abstract="",
        authors=[],
        published="2026",
        url=None,
        source="arxiv",
    )
    ids = SemanticScholarClient._reference_lookup_ids_for_record(record)
    assert ids == ["ARXIV:2602.10603"]


def test_fetch_reference_queries_falls_back_to_arxiv_id() -> None:
    record = PaperRecord(
        paper_id="doi:10.48550/arXiv.2602.10603",
        title="dnaHNet",
        abstract="",
        authors=[],
        published="2026",
        url=None,
        source="semantic_scholar",
    )
    client = SemanticScholarClient(_settings())
    try:
        with patch.object(
            client,
            "_fetch_references_for_lookup_id",
            side_effect=[[], ["Ref A", "Ref B", "Ref C"]],
        ) as fetch:
            refs = client.fetch_reference_queries(record)
        assert refs == ["Ref A", "Ref B", "Ref C"]
        assert [call.args[0] for call in fetch.call_args_list] == [
            "ARXIV:2602.10603",
            "DOI:10.48550/arXiv.2602.10603",
        ]
    finally:
        client.close()


def test_format_reference_item_uses_cited_paper() -> None:
    formatted = SemanticScholarClient._format_reference_item(
        {
            "citedPaper": {
                "title": "Attention Is All You Need",
                "authors": [{"name": "Ashish Vaswani"}],
                "year": 2017,
                "externalIds": {"DOI": "10.1234/example"},
            }
        }
    )
    assert "Attention Is All You Need" in formatted
    assert "Ashish Vaswani" in formatted
    assert "2017" in formatted


def test_fetch_reference_queries_stops_after_first_success() -> None:
    record = PaperRecord(
        paper_id="arxiv:2602.10603v3",
        title="dnaHNet",
        abstract="",
        authors=[],
        published="2026",
        url=None,
        source="arxiv",
    )
    client = SemanticScholarClient(_settings())
    try:
        with patch.object(
            client,
            "_fetch_references_for_lookup_id",
            return_value=["Ref A", "Ref B", "Ref C"],
        ) as fetch:
            refs = client.fetch_reference_queries(record)
        assert refs == ["Ref A", "Ref B", "Ref C"]
        fetch.assert_called_once_with("ARXIV:2602.10603", limit=500)
    finally:
        client.close()
