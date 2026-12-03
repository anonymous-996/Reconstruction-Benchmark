"""Tests for canonical paper deduplication."""

from ai_professor.models.schemas import PaperRecord
from ai_professor.search.paper_identity import (
    canonical_paper_key,
    dedupe_paper_ids,
    dedupe_paper_records,
    dedupe_seed_ref_list,
    dedupe_seed_refs,
    seed_ref_identity_key,
)


def test_arxiv_version_aliases_share_key() -> None:
    assert canonical_paper_key("arxiv:2605.28440v1") == "arxiv:2605.28440"
    assert canonical_paper_key("arxiv:2605.28440") == "arxiv:2605.28440"


def test_arxiv_doi_mirror_shares_key() -> None:
    assert canonical_paper_key("arxiv:2410.20187v1") == "arxiv:2410.20187"
    assert canonical_paper_key("doi:10.48550/arXiv.2410.20187") == "arxiv:2410.20187"


def test_dedupe_paper_ids_from_user_example() -> None:
    ids = [
        "arxiv:2605.28440v1",
        "arxiv:2605.28440",
        "arxiv:2410.20187v1",
        "doi:10.48550/arXiv.2410.20187",
        "arxiv:1506.02157v5",
    ]
    assert dedupe_paper_ids(ids) == [
        "arxiv:2605.28440",
        "arxiv:2410.20187",
        "arxiv:1506.02157",
    ]


def test_dedupe_paper_records_keeps_best_score_and_top_k() -> None:
    records = [
        PaperRecord(
            paper_id="arxiv:2605.28440v1",
            title="A",
            abstract="",
            source="arxiv",
            relevance_score=0.4,
        ),
        PaperRecord(
            paper_id="arxiv:2605.28440",
            title="A",
            abstract="",
            source="arxiv",
            relevance_score=0.9,
        ),
        PaperRecord(
            paper_id="arxiv:1506.02157v5",
            title="B",
            abstract="",
            source="arxiv",
            relevance_score=0.8,
        ),
    ]
    deduped = dedupe_paper_records(records, top_k=5)
    assert len(deduped) == 2
    assert deduped[0].paper_id == "arxiv:2605.28440"
    assert deduped[1].paper_id == "arxiv:1506.02157"


def test_dedupe_seed_ref_list_removes_case_insensitive_titles() -> None:
    title = "Mixtures Closest to a Given Measure"
    refs = [title, title.upper(), "Paper B"]
    assert dedupe_seed_ref_list(refs) == [title, "Paper B"]


def test_dedupe_seed_refs_skips_known_completed_result_identity() -> None:
    class _Result:
        seed_paper_id = "arxiv:2401.12345"
        seed_paper_title = "Paper A"
        seed_query = "Paper A"

    all_refs, added = dedupe_seed_refs(
        ["arxiv:2401.12345", "Paper C"],
        existing_refs=["Paper A", "Paper B"],
        completed_results=[_Result()],
    )
    assert added == ["Paper C"]
    assert all_refs == ["Paper A", "Paper B", "Paper C"]


def test_seed_ref_identity_key_normalizes_titles() -> None:
    assert seed_ref_identity_key("Paper Title") == seed_ref_identity_key("paper title")
