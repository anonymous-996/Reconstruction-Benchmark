"""Tests for remote bibliography lookup on title-based seed papers."""

from unittest.mock import MagicMock, patch

from ai_professor.models.schemas import PaperRecord
from ai_professor.search.references import collect_reference_queries


def _paper() -> PaperRecord:
    return PaperRecord(
        paper_id="doi:10.1234/example",
        title="Example Paper",
        abstract="Abstract",
        authors=["A Author"],
        published="2024-06-01",
        url="https://doi.org/10.1234/example",
        source="crossref",
    )


def test_collect_reference_queries_from_title_uses_semantic_scholar() -> None:
    refs = [
        "Vaswani et al., Attention is All You Need, NeurIPS 2017",
        "Brown et al., Language Models are Few-Shot Learners, NeurIPS 2020",
        "Devlin et al., BERT: Pre-training of Deep Bidirectional Transformers, 2019",
    ]
    mock_client = MagicMock()
    mock_client.fetch_reference_queries.return_value = refs

    with (
        patch("ai_professor.search.references.resolve_seed_paper", return_value=_paper()),
        patch(
            "ai_professor.search.references.SemanticScholarClient",
            return_value=mock_client,
        ),
        patch("ai_professor.search.references.fetch_crossref_reference_strings", return_value=[]),
        patch("ai_professor.search.references.fetch_openalex_reference_strings", return_value=[]),
        patch("ai_professor.search.references._collect_arxiv_pdf_reference_queries", return_value=[]),
        patch(
            "ai_professor.search.references._collect_openreview_pdf_reference_queries",
            return_value=[],
        ),
    ):
        queries = collect_reference_queries(seed_paper_ref="Example Paper")

    assert queries == refs
    mock_client.fetch_reference_queries.assert_called_once()
    mock_client.close.assert_called_once()


def test_collect_reference_queries_falls_back_to_crossref() -> None:
    mock_client = MagicMock()
    mock_client.fetch_reference_queries.return_value = []

    with (
        patch("ai_professor.search.references.resolve_seed_paper", return_value=_paper()),
        patch(
            "ai_professor.search.references.SemanticScholarClient",
            return_value=mock_client,
        ),
        patch(
            "ai_professor.search.references.fetch_crossref_reference_strings",
            return_value=[
                "Vaswani et al., Attention is All You Need, NeurIPS 2017",
                "Brown et al., Language Models are Few-Shot Learners, NeurIPS 2020",
                "Devlin et al., BERT: Pre-training of Deep Bidirectional Transformers, 2019",
            ],
        ),
        patch("ai_professor.search.references.fetch_openalex_reference_strings", return_value=[]),
        patch("ai_professor.search.references._collect_arxiv_pdf_reference_queries", return_value=[]),
        patch(
            "ai_professor.search.references._collect_openreview_pdf_reference_queries",
            return_value=[],
        ),
    ):
        queries = collect_reference_queries(seed_paper_ref="Example Paper")

    assert len(queries) == 3


def test_collect_reference_queries_falls_back_to_openalex() -> None:
    mock_client = MagicMock()
    mock_client.fetch_reference_queries.return_value = []

    with (
        patch("ai_professor.search.references.resolve_seed_paper", return_value=_paper()),
        patch(
            "ai_professor.search.references.SemanticScholarClient",
            return_value=mock_client,
        ),
        patch("ai_professor.search.references.fetch_crossref_reference_strings", return_value=[]),
        patch(
            "ai_professor.search.references.fetch_openalex_reference_strings",
            return_value=[
                "Vaswani et al., Attention is All You Need, NeurIPS 2017",
                "Brown et al., Language Models are Few-Shot Learners, NeurIPS 2020",
                "Devlin et al., BERT: Pre-training of Deep Bidirectional Transformers, 2019",
            ],
        ),
        patch("ai_professor.search.references._collect_arxiv_pdf_reference_queries", return_value=[]),
        patch(
            "ai_professor.search.references._collect_openreview_pdf_reference_queries",
            return_value=[],
        ),
    ):
        queries = collect_reference_queries(seed_paper_ref="Example Paper")

    assert len(queries) == 3


def test_collect_reference_queries_merges_sources_and_dedupes() -> None:
    mock_client = MagicMock()
    mock_client.fetch_reference_queries.return_value = [
        "Alpha et al., Paper A, 2020",
        "Beta et al., Paper B, 2021",
    ]

    with (
        patch("ai_professor.search.references.resolve_seed_paper", return_value=_paper()),
        patch(
            "ai_professor.search.references.SemanticScholarClient",
            return_value=mock_client,
        ),
        patch(
            "ai_professor.search.references.fetch_crossref_reference_strings",
            return_value=[
                "Beta et al., Paper B, 2021",
                "Gamma et al., Paper C, 2022",
            ],
        ),
        patch(
            "ai_professor.search.references.fetch_openalex_reference_strings",
            return_value=["Delta et al., Paper D, 2023"],
        ),
        patch("ai_professor.search.references._collect_arxiv_pdf_reference_queries", return_value=[]),
        patch(
            "ai_professor.search.references._collect_openreview_pdf_reference_queries",
            return_value=[],
        ),
    ):
        queries = collect_reference_queries(seed_paper_ref="Example Paper")

    assert len(queries) == 4
    assert queries.count("Beta et al., Paper B, 2021") == 1


def test_collect_reference_queries_falls_back_to_arxiv_pdf() -> None:
    paper = PaperRecord(
        paper_id="arxiv:2512.18311v1",
        title="Monitoring Monitorability",
        abstract="Abstract",
        authors=["A Author"],
        published="2025-12-01",
        url="https://arxiv.org/abs/2512.18311",
        source="arxiv",
    )
    mock_client = MagicMock()
    mock_client.fetch_reference_queries.return_value = []

    with (
        patch("ai_professor.search.references.resolve_seed_paper", return_value=paper),
        patch(
            "ai_professor.search.references.SemanticScholarClient",
            return_value=mock_client,
        ),
        patch("ai_professor.search.references.fetch_crossref_reference_strings", return_value=[]),
        patch("ai_professor.search.references.fetch_openalex_reference_strings", return_value=[]),
        patch(
            "ai_professor.search.references.download_arxiv_pdf_bytes",
            return_value=b"%PDF-1.4",
        ),
        patch(
            "ai_professor.search.references._collect_openreview_pdf_reference_queries",
            return_value=[],
        ),
        patch(
            "ai_professor.search.references.extract_references_from_pdf_bytes",
            return_value=[
                "Vaswani et al., Attention is All You Need, NeurIPS 2017",
                "Brown et al., Language Models are Few-Shot Learners, NeurIPS 2020",
                "Devlin et al., BERT: Pre-training of Deep Bidirectional Transformers, 2019",
            ],
        ),
    ):
        queries = collect_reference_queries(
            seed_paper_ref="Monitoring Monitorability",
            target_paper=paper,
        )

    assert len(queries) == 3


def test_collect_reference_queries_falls_back_to_openreview_pdf() -> None:
    paper = PaperRecord(
        paper_id="openreview:forum123",
        title="PhotoAgent: Exploratory Visual Aesthetic Planning with Large Vision Models",
        abstract="Abstract",
        authors=["Mingde Yao"],
        published="2026",
        url="https://openreview.net/forum?id=forum123",
        source="openreview",
    )
    mock_client = MagicMock()
    mock_client.fetch_reference_queries.return_value = []

    with (
        patch("ai_professor.search.references.resolve_seed_paper", return_value=paper),
        patch(
            "ai_professor.search.references.SemanticScholarClient",
            return_value=mock_client,
        ),
        patch("ai_professor.search.references.fetch_crossref_reference_strings", return_value=[]),
        patch("ai_professor.search.references.fetch_openalex_reference_strings", return_value=[]),
        patch("ai_professor.search.references._collect_arxiv_pdf_reference_queries", return_value=[]),
        patch(
            "ai_professor.search.references.download_openreview_pdf_bytes",
            return_value=b"%PDF-1.4",
        ),
        patch(
            "ai_professor.search.references.extract_references_from_pdf_bytes",
            return_value=[
                "Vaswani et al., Attention is All You Need, NeurIPS 2017",
                "Brown et al., Language Models are Few-Shot Learners, NeurIPS 2020",
                "Devlin et al., BERT: Pre-training of Deep Bidirectional Transformers, 2019",
            ],
        ),
    ):
        queries = collect_reference_queries(
            seed_paper_ref=paper.title,
            target_paper=paper,
        )

    assert len(queries) == 3
