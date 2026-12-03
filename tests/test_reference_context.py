"""Tests for reference context construction without duplicate seed resolution."""

from unittest.mock import MagicMock, patch

from ai_professor.models.schemas import PaperRecord
from ai_professor.search.references import build_reference_context


def _paper() -> PaperRecord:
    return PaperRecord(
        paper_id="doi:10.48550/arXiv.2602.10603",
        title="dnaHNet",
        abstract="Abstract",
        authors=["A Author"],
        published="2026-02-01",
        url="https://arxiv.org/abs/2602.10603",
        source="semantic_scholar",
    )


def test_build_reference_context_resolves_seed_once() -> None:
    paper = _paper()
    with (
        patch("ai_professor.search.references.resolve_seed_paper", return_value=paper) as resolve,
        patch(
            "ai_professor.search.references.collect_reference_queries",
            return_value=["Ref A", "Ref B", "Ref C"],
        ) as collect,
        patch(
            "ai_professor.search.references.resolve_reference_query",
            return_value=PaperRecord(
                paper_id="doi:10.1234/ref",
                title="Ref A",
                abstract="",
                authors=[],
                published="2020-01-01",
                url=None,
                source="crossref",
            ),
        ),
    ):
        context = build_reference_context(seed_paper_ref="dnaHNet")

    resolve.assert_called_once()
    collect.assert_called_once()
    assert collect.call_args.kwargs["target_paper"] is paper
    assert context.target_paper is paper
