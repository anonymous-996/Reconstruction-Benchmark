"""Tests for arXiv metadata extraction from PDF text."""

from datetime import date

from ai_professor.search.arxiv_client import (
    extract_arxiv_id_from_text,
    extract_arxiv_margin_publication_date,
    publication_date_from_arxiv_text,
)


def test_extract_arxiv_margin_publication_date_from_watermark() -> None:
    text = "arXiv:2512.18311v1 [cs.AI] 20 Dec 2025"
    assert extract_arxiv_margin_publication_date(text) == date(2025, 12, 20)


def test_extract_arxiv_margin_publication_date_without_category() -> None:
    text = "Some header\narXiv:2401.12345v2  3 January 2024\nTitle"
    assert extract_arxiv_margin_publication_date(text) == date(2024, 1, 3)


def test_extract_arxiv_id_from_text() -> None:
    text = "Preprint watermark arXiv:2512.18311v1 [cs.AI] 20 Dec 2025"
    assert extract_arxiv_id_from_text(text) == "2512.18311v1"


def test_publication_date_from_arxiv_text_prefers_margin_over_api() -> None:
    text = "arXiv:2512.18311v1 [cs.AI] 20 Dec 2025"
    assert publication_date_from_arxiv_text(text) == date(2025, 12, 20)
