"""Tests for Step A cutoff resolution from uploaded PDFs."""

from datetime import date
from unittest.mock import patch

from ai_professor.models.schemas import PaperRecord
from ai_professor.search.dates import parse_cutoff_date
from ai_professor.search.references import resolve_seed_step_a_cutoff


def test_resolve_seed_step_a_cutoff_from_arxiv_watermark_in_pdf() -> None:
    seed = PaperRecord(
        paper_id="local:abc",
        title="Uploaded paper",
        abstract="Abstract",
        published=None,
        source="local",
    )
    pdf_text = "arXiv:2512.18311v1 [cs.AI] 20 Dec 2025\n\nSome paper content"

    with patch(
        "ai_professor.search.references._read_local_upload_text",
        return_value=pdf_text,
    ):
        cutoff = resolve_seed_step_a_cutoff(
            seed,
            seed_paper_ref="local:abc",
        )

    assert cutoff == date(2025, 12, 20)


def test_resolve_seed_step_a_cutoff_accepts_crossref_published_date() -> None:
    seed = PaperRecord(
        paper_id="doi:10.1234/example",
        title="Example",
        abstract="Abstract",
        published="2026-2-24",
        source="crossref",
    )
    cutoff = resolve_seed_step_a_cutoff(seed, seed_paper_ref="Example")
    assert cutoff == date(2026, 2, 24)
    assert parse_cutoff_date("2026-2-24") == date(2026, 2, 24)
