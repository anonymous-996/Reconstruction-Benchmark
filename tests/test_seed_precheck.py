"""Tests for reconstruction seed precheck."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from ai_professor.models.schemas import PaperRecord
from ai_professor.search.seed_precheck import (
    SEED_PRECHECK_MIN_READY_RATIO,
    is_precheck_launch_ready,
    precheck_seed_paper,
    precheck_seed_papers_with_progress,
    summarize_precheck_results,
)
from ai_professor.search.seed_precheck_cache import (
    SeedPrecheckCache,
    get_seed_precheck_cache,
    reset_seed_precheck_cache,
)


def _paper(*, paper_id: str = "doi:10.1234/example", title: str = "Example Paper") -> PaperRecord:
    return PaperRecord(
        paper_id=paper_id,
        title=title,
        abstract="Abstract",
        authors=["A Author"],
        published="2024-06-01",
        url="https://doi.org/10.1234/example",
        source="crossref",
    )


def test_precheck_seed_paper_ready() -> None:
    paper = _paper()
    with (
        patch("ai_professor.search.seed_precheck.resolve_seed_paper", return_value=paper),
        patch(
            "ai_professor.search.seed_precheck.collect_reference_queries",
            return_value=["ref-a", "ref-b", "ref-c"],
        ),
        patch(
            "ai_professor.search.seed_precheck._count_step_a_visible",
            return_value=(3, "2024-06-01"),
        ),
    ):
        result = precheck_seed_paper("Example Paper", use_cache=False)

    assert result["ready"] is True
    assert result["has_doi"] is True
    assert result["online_ref_count"] == 3
    assert result["step_a_visible_count"] == 3
    assert result["issues"] == []


def test_precheck_seed_paper_fails_without_enough_online_refs() -> None:
    paper = _paper()
    with (
        patch("ai_professor.search.seed_precheck.resolve_seed_paper", return_value=paper),
        patch(
            "ai_professor.search.seed_precheck.collect_reference_queries",
            side_effect=ValueError("Could only find 1 references"),
        ),
    ):
        result = precheck_seed_paper("Example Paper", use_cache=False)

    assert result["ready"] is False
    assert result["resolved"] is True
    assert result["online_ref_count"] == 0
    assert any("1 reference" in issue for issue in result["issues"])
    assert result["suggestion"]


def test_precheck_seed_paper_allows_local_upload_without_doi() -> None:
    paper = PaperRecord(
        paper_id="local:upload-1",
        title="Uploaded Paper",
        abstract="Abstract",
        authors=[],
        published="2024-01-01",
        url=None,
        source="local",
    )
    with (
        patch("ai_professor.search.seed_precheck.resolve_seed_paper", return_value=paper),
        patch(
            "ai_professor.search.seed_precheck.collect_reference_queries",
            return_value=["ref-a", "ref-b", "ref-c"],
        ),
        patch(
            "ai_professor.search.seed_precheck._count_step_a_visible",
            return_value=(3, "2024-01-01"),
        ),
    ):
        result = precheck_seed_paper("local:upload-1", use_cache=False)

    assert result["ready"] is True
    assert result["has_doi"] is False


def test_precheck_seed_papers_with_progress_emits_complete() -> None:
    paper = _paper()
    with (
        patch("ai_professor.search.seed_precheck.resolve_seed_paper", return_value=paper),
        patch(
            "ai_professor.search.seed_precheck.collect_reference_queries",
            return_value=["ref-a", "ref-b", "ref-c"],
        ),
        patch(
            "ai_professor.search.seed_precheck._count_step_a_visible",
            return_value=(3, "2024-06-01"),
        ),
    ):
        events = list(precheck_seed_papers_with_progress(["Example Paper", "Other Paper"]))

    assert events[0]["type"] == "progress"
    assert events[1]["type"] == "checked"
    assert events[-1]["type"] == "complete"
    assert events[-1]["ready_count"] == 2
    assert events[-1]["all_ready"] is True
    assert events[-1]["launch_ready"] is True
    assert events[-1]["ready_ratio"] == 1.0
    assert events[-1]["min_ready_ratio"] == SEED_PRECHECK_MIN_READY_RATIO


def test_is_precheck_launch_ready_threshold() -> None:
    assert is_precheck_launch_ready(0, 10) is False
    assert is_precheck_launch_ready(6, 10) is False
    assert is_precheck_launch_ready(7, 10) is True
    assert is_precheck_launch_ready(135, 153) is True
    assert is_precheck_launch_ready(106, 153) is False


def test_precheck_seed_papers_with_progress_can_pause() -> None:
    calls = {"n": 0}

    def cancel_after_first() -> bool:
        return calls["n"] >= 1

    def fake_precheck(seed_ref: str, *, settings=None, index: int = 0):
        calls["n"] += 1
        return {
            "seed_ref": seed_ref,
            "index": index,
            "ready": True,
            "issues": [],
        }

    with patch(
        "ai_professor.search.seed_precheck.precheck_seed_paper",
        side_effect=fake_precheck,
    ):
        events = list(
            precheck_seed_papers_with_progress(
                ["Paper A", "Paper B", "Paper C"],
                should_cancel=cancel_after_first,
            )
        )

    assert any(event["type"] == "paused" for event in events)
    paused = next(event for event in events if event["type"] == "paused")
    assert paused["checked"] == 1
    assert len(paused["results"]) == 1
    assert not any(event["type"] == "complete" for event in events)


def test_summarize_precheck_results() -> None:
    text = summarize_precheck_results(
        [
            {"ready": True, "title": "Good", "seed_ref": "Good", "issues": []},
            {
                "ready": False,
                "title": "Bad",
                "seed_ref": "Bad",
                "issues": ["Only 1 reference(s) found online; need at least 3."],
            },
        ]
    )
    assert "1 of 2" in text
    assert "Bad" in text


def test_seed_precheck_cache_roundtrip(tmp_path: Path) -> None:
    reset_seed_precheck_cache()
    cache = get_seed_precheck_cache(tmp_path)
    cache.set(
        "Example Paper",
        {
            "seed_ref": "Example Paper",
            "ready": True,
            "resolved": True,
            "has_doi": True,
            "doi": "10.1234/example",
            "issues": [],
            "index": 99,
        },
    )
    hit = cache.get("Example Paper")
    assert hit is not None
    assert hit["ready"] is True
    assert "index" not in hit

    reset_seed_precheck_cache()
    reloaded = SeedPrecheckCache(tmp_path / "seed_precheck_cache.json")
    assert reloaded.get("Example Paper")["doi"] == "10.1234/example"


def test_precheck_seed_paper_uses_disk_cache(tmp_path: Path) -> None:
    reset_seed_precheck_cache()
    paper = _paper()
    with (
        patch("ai_professor.search.seed_precheck.get_settings") as get_settings_mock,
        patch("ai_professor.search.seed_precheck.resolve_seed_paper", return_value=paper) as resolve_mock,
        patch(
            "ai_professor.search.seed_precheck.collect_reference_queries",
            return_value=["ref-a", "ref-b", "ref-c"],
        ),
        patch(
            "ai_professor.search.seed_precheck._count_step_a_visible",
            return_value=(3, "2024-06-01"),
        ),
        patch(
            "ai_professor.search.seed_precheck.get_seed_precheck_cache",
            return_value=get_seed_precheck_cache(tmp_path),
        ),
    ):
        settings = type("S", (), {"data_output_dir": tmp_path})()
        get_settings_mock.return_value = settings
        first = precheck_seed_paper("Example Paper", settings=settings, use_cache=True)
        second = precheck_seed_paper("Example Paper", settings=settings, use_cache=True)

    assert first["from_cache"] is False
    assert second["from_cache"] is True
    assert resolve_mock.call_count == 1
    assert second["ready"] is True
    reset_seed_precheck_cache()
