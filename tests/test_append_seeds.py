"""Tests for appending seed papers to completed reconstruction benchmark runs."""

from __future__ import annotations

from datetime import datetime, timezone

from ai_professor.jobs.manager import RunJobManager
from ai_professor.jobs.models import RunEvent, RunJob, RunStatus
from ai_professor.models.enums import InputMode
from ai_professor.models.schemas import PipelineResult
from ai_professor.pipeline.checkpoint import (
    build_append_seeds_checkpoint,
    build_interrupted_append_checkpoint_from_events,
    can_resume,
)


def _completed_benchmark_job() -> RunJob:
    started_at = datetime(2026, 7, 7, tzinfo=timezone.utc)
    results = [
        PipelineResult(
            run_id="run-1",
            started_at=started_at,
            seed_paper_id="doi:10.1/a",
            seed_paper_title="Paper A",
            seed_query="Paper A",
            input_mode=InputMode.RECONSTRUCTION,
            participants={"deepseek-v4-pro": "deepseek/deepseek-v4-pro"},
            sessions=[],
            candidate_pool=[],
            tournament_matches=[],
        ),
        PipelineResult(
            run_id="run-1",
            started_at=started_at,
            seed_paper_id="doi:10.1/b",
            seed_paper_title="Paper B",
            seed_query="Paper B",
            input_mode=InputMode.RECONSTRUCTION,
            participants={"deepseek-v4-pro": "deepseek/deepseek-v4-pro"},
            sessions=[],
            candidate_pool=[],
            tournament_matches=[],
        ),
    ]
    return RunJob(
        run_id="run-1",
        seed_paper="Paper A",
        seed_papers=["Paper A", "Paper B"],
        input_mode=InputMode.RECONSTRUCTION,
        selected_models=["deepseek/deepseek-v4-pro"],
        status=RunStatus.COMPLETED,
        results=results,
        events=[
            RunEvent(
                timestamp=started_at,
                event_type="run_started",
                payload={
                    "input_mode": "reconstruction",
                    "seed_paper_count": 2,
                    "seed_papers": ["Paper A", "Paper B"],
                    "participants": {"deepseek-v4-pro": "deepseek/deepseek-v4-pro"},
                    "proposer_order": ["deepseek-v4-pro"],
                    "judge_model_ids": ["anthropic/claude-opus-4.8"],
                },
            ),
        ],
    )


def test_build_append_seeds_checkpoint_adds_only_new_papers() -> None:
    job = _completed_benchmark_job()
    checkpoint = build_append_seeds_checkpoint(
        job.run_id,
        existing_seed_papers=job.seed_papers,
        events=job.events,
        completed_results=job.results,
        new_seed_papers=["Paper B", "Paper C", "Paper D"],
    )
    assert checkpoint is not None
    assert checkpoint.benchmark_append_mode is True
    assert checkpoint.benchmark_remaining_seeds == ["Paper C", "Paper D"]
    assert checkpoint.seed_query.splitlines() == ["Paper A", "Paper B", "Paper C", "Paper D"]
    assert can_resume(checkpoint)


def test_build_append_seeds_checkpoint_returns_none_when_all_duplicates() -> None:
    job = _completed_benchmark_job()
    checkpoint = build_append_seeds_checkpoint(
        job.run_id,
        existing_seed_papers=job.seed_papers,
        events=job.events,
        completed_results=job.results,
        new_seed_papers=["paper a", "Paper B"],
    )
    assert checkpoint is None


def test_build_append_seeds_checkpoint_skips_title_matching_completed_result() -> None:
    job = _completed_benchmark_job()
    job.results[0] = job.results[0].model_copy(
        update={
            "seed_paper_id": "arxiv:2401.12345",
            "seed_paper_title": "Paper A",
            "seed_query": "Paper A",
        },
    )
    checkpoint = build_append_seeds_checkpoint(
        job.run_id,
        existing_seed_papers=job.seed_papers,
        events=job.events,
        completed_results=job.results,
        new_seed_papers=["arxiv:2401.12345", "Paper C"],
    )
    assert checkpoint is not None
    assert checkpoint.benchmark_remaining_seeds == ["Paper C"]


def test_build_interrupted_append_checkpoint_from_events() -> None:
    job = _completed_benchmark_job()
    job.events.append(
        RunEvent(
            timestamp=job.events[0].timestamp,
            event_type="run_continued",
            payload={
                "input_mode": "reconstruction",
                "completed_papers": 2,
                "remaining_papers": 1,
                "total_papers": 3,
                "append_mode": True,
                "seed_papers": ["Paper A", "Paper B", "Paper C"],
                "participants": {"deepseek-v4-pro": "deepseek/deepseek-v4-pro"},
                "proposer_order": ["deepseek-v4-pro"],
                "judge_model_ids": ["anthropic/claude-opus-4.8"],
            },
        )
    )
    checkpoint = build_interrupted_append_checkpoint_from_events(
        job.run_id,
        events=job.events,
        completed_results=job.results,
    )
    assert checkpoint is not None
    assert checkpoint.benchmark_append_mode is True
    assert checkpoint.benchmark_remaining_seeds == ["Paper C"]
    assert can_resume(checkpoint)


def test_append_seed_papers_rejects_non_completed_runs() -> None:
    manager = RunJobManager()
    job = _completed_benchmark_job()
    job.status = RunStatus.RUNNING
    manager._jobs[job.run_id] = job

    class _Settings:
        semantic_scholar_enabled = False

    try:
        manager.append_seed_papers(job.run_id, ["Paper C"], settings=_Settings())  # type: ignore[arg-type]
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "completed" in str(exc).lower()
