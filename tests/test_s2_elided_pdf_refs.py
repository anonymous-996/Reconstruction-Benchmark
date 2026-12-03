"""Tests for Semantic Scholar elided-reference PDF recovery."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from ai_professor.config import Settings
from ai_professor.models.schemas import PaperRecord
from ai_professor.search.semantic_scholar_client import SemanticScholarClient


def test_fetch_references_recovers_from_elided_pdf_disclaimer(tmp_path) -> None:
    settings = Settings(
        openrouter_api_key="test-key",
        data_output_dir=tmp_path / "data",
        semantic_scholar_enabled=True,
        reference_resolution_delay_sec=0,
    )
    client = SemanticScholarClient(settings)
    paper = PaperRecord(
        paper_id="s2:abc",
        title="ReViT",
        abstract="",
        source="semantic_scholar",
    )

    payload = {
        "data": None,
        "citingPaperInfo": {
            "openAccessPdf": {
                "url": "",
                "disclaimer": (
                    "Notice: The following paper fields have been elided by the "
                    "publisher: {'references'}. Paper or abstract available at "
                    "http://example.edu/paper.pdf, which is subject to the license."
                ),
            }
        },
    }

    with (
        patch.object(client, "_request_with_retry", return_value=payload),
        patch.object(client, "_client") as mock_http,
        patch(
            "ai_professor.search.reference_extraction.extract_references_from_pdf_bytes",
            return_value=[
                "A Author, Paper One, 2020",
                "B Author, Paper Two, 2021",
                "C Author, Paper Three, 2022",
            ],
        ),
    ):
        mock_http.get.return_value = MagicMock(
            content=b"%PDF-1.4",
            raise_for_status=MagicMock(),
        )
        refs = client.fetch_reference_queries(paper)

    assert len(refs) == 3
    mock_http.get.assert_called_once()
    client.close()


def test_normalize_pdf_url_converts_arxiv_abs() -> None:
    url = SemanticScholarClient._normalize_pdf_url("https://arxiv.org/abs/2602.13106")
    assert url == "https://arxiv.org/pdf/2602.13106.pdf"
