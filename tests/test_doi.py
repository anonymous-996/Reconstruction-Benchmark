"""Tests for DOI and publisher URL parsing."""

from __future__ import annotations

from ai_professor.search.doi import extract_doi_candidates, looks_like_doi_or_publisher_url


def test_extract_doi_from_nature_url() -> None:
    dois = extract_doi_candidates("https://www.nature.com/articles/s41929-025-01398-3")
    assert dois == ["10.1038/s41929-025-01398-3"]


def test_extract_doi_from_doi_org() -> None:
    dois = extract_doi_candidates("https://doi.org/10.1038/s41929-025-01398-3")
    assert dois == ["10.1038/s41929-025-01398-3"]


def test_extract_doi_from_prefix() -> None:
    dois = extract_doi_candidates("doi:10.1038/s41929-025-01398-3")
    assert dois == ["10.1038/s41929-025-01398-3"]


def test_looks_like_publisher_url() -> None:
    assert looks_like_doi_or_publisher_url("https://www.nature.com/articles/s41929-025-01398-3")
    assert looks_like_doi_or_publisher_url("doi:10.1038/s41929-025-01398-3")
    assert not looks_like_doi_or_publisher_url("General reactive element-based machine learning potentials")
