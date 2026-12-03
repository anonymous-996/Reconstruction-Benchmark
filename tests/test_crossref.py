"""Tests for Crossref DOI lookup."""

from __future__ import annotations

from ai_professor.search.crossref_client import (
    _published_from_crossref_date_parts,
    fetch_crossref_doi,
    search_crossref_by_title,
)


def test_published_from_crossref_date_parts_zero_pads() -> None:
    assert _published_from_crossref_date_parts([2026, 2, 24]) == "2026-02-24"
    assert _published_from_crossref_date_parts([2026]) == "2026"
    assert _published_from_crossref_date_parts([2026, 2]) == "2026-02-01"


def test_fetch_nature_paper_doi() -> None:
    record = fetch_crossref_doi("10.1038/s41929-025-01398-3")
    assert record is not None
    assert "machine learning potentials" in record.title.lower()
    assert record.paper_id == "doi:10.1038/s41929-025-01398-3"
    assert record.url is not None


def test_search_crossref_by_nature_title() -> None:
    title = (
        "General reactive element-based machine learning potentials "
        "for heterogeneous catalysis"
    )
    record = search_crossref_by_title(title)
    assert record is not None
    assert "machine learning potentials" in record.title.lower()
    assert record.paper_id == "doi:10.1038/s41929-025-01398-3"
