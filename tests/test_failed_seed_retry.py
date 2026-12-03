"""Tests for retrying failed reconstruction benchmark seeds."""

from __future__ import annotations

from datetime import datetime, timezone

from ai_professor.jobs.manager import RunJobManager
from ai_professor.jobs.models import RunEvent, RunJob, RunStatus
from ai_professor.models.enums import InputMode
from ai_professor.models.schemas import PipelineResult
from ai_professor.pipeline.checkpoint import (
    apply_seed_overrides_to_checkpoint,
    build_failed_seeds_retry_checkpoint,
    can_resume,
    deferred_failed_seeds_for_retry,
    extract_failed_seeds_from_events,
    reconcile_failed_seeds_from_events,
)


def _benchmark_events() -> list[RunEvent]:
    started_at = datetime(2026, 7, 7, tzinfo=timezone.utc)
    return [
        RunEvent(
            timestamp=started_at,
            event_type="run_started",
            payload={
                "input_mode": "reconstruction",
                "seed_paper_count": 3,
                "seed_papers": [
                    "Paper A",
                    "Paper B",
                    "Paper C",
                ],
                "participants": {"deepseek-v4-pro": "deepseek/deepseek-v4-pro"},
                "proposer_order": ["deepseek-v4-pro"],
                "judge_model_ids": ["anthropic/claude-opus-4.8"],
            },
        ),
        RunEvent(
            timestamp=started_at,
            event_type="references_resolved",
            payload={
                "paper_index": 1,
                "paper_total": 3,
                "seed_paper_ref": "Paper A",
                "seed_paper_id": "doi:10.1/example",
                "seed_paper_title": "Paper A",
                "reference_count": 5,
            },
        ),
        RunEvent(
            timestamp=started_at,
            event_type="seed_paper_failed",
            payload={
                "paper_index": 2,
                "paper_total": 3,
                "seed_paper_ref": "Paper B",
                "error": "No matching paper found for 'Paper B'.",
            },
        ),
        RunEvent(
            timestamp=started_at,
            event_type="seed_paper_failed",
            payload={
                "paper_index": 3,
                "paper_total": 3,
                "seed_paper_ref": "Paper C",
                "error": "Could only find 0 references for 'Paper C'; need at least 3.",
            },
        ),
        RunEvent(
            timestamp=started_at,
            event_type="benchmark_completed",
            payload={
                "total_papers": 1,
                "failed_seed_count": 2,
                "failed_seeds": [
                    {
                        "paper_index": 2,
                        "seed_paper_ref": "Paper B",
                        "error": "No matching paper found for 'Paper B'.",
                    },
                    {
                        "paper_index": 3,
                        "seed_paper_ref": "Paper C",
                        "error": "Could only find 0 references for 'Paper C'; need at least 3.",
                    },
                ],
            },
        ),
    ]


def test_extract_failed_seeds_from_benchmark_completed() -> None:
    events = _benchmark_events()
    failed = extract_failed_seeds_from_events(events)
    assert len(failed) == 2
    assert failed[0]["seed_paper_ref"] == "Paper B"
    assert failed[1]["seed_paper_ref"] == "Paper C"


def test_reconcile_failed_seeds_when_benchmark_completed_clears_failures() -> None:
    events = _benchmark_events()
    events.append(
        RunEvent(
            timestamp=events[-1].timestamp,
            event_type="references_resolved",
            payload={
                "paper_index": 2,
                "paper_total": 3,
                "seed_paper_ref": "Paper B",
                "seed_paper_id": "doi:10.1/example-b",
                "seed_paper_title": "Paper B",
                "reference_count": 4,
            },
        )
    )
    events.append(
        RunEvent(
            timestamp=events[-1].timestamp,
            event_type="benchmark_completed",
            payload={
                "total_papers": 2,
                "failed_seed_count": 0,
                "failed_seeds": [],
            },
        )
    )

    failed = reconcile_failed_seeds_from_events(events, completed_result_count=2)
    assert len(failed) == 1
    assert failed[0]["paper_index"] == 3
    assert failed[0]["seed_paper_ref"] == "Paper C"
    assert "Paper C" in failed[0]["error"]


def test_reconcile_failed_seeds_when_all_retries_succeed() -> None:
    events = _benchmark_events()
    events.extend(
        [
            RunEvent(
                timestamp=events[-1].timestamp,
                event_type="references_resolved",
                payload={
                    "paper_index": 2,
                    "paper_total": 3,
                    "seed_paper_ref": "Paper B",
                    "seed_paper_id": "doi:10.1/example-b",
                    "seed_paper_title": "Paper B",
                    "reference_count": 4,
                },
            ),
            RunEvent(
                timestamp=events[-1].timestamp,
                event_type="references_resolved",
                payload={
                    "paper_index": 3,
                    "paper_total": 3,
                    "seed_paper_ref": "Paper C",
                    "seed_paper_id": "doi:10.1/example-c",
                    "seed_paper_title": "Paper C",
                    "reference_count": 4,
                },
            ),
            RunEvent(
                timestamp=events[-1].timestamp,
                event_type="benchmark_completed",
                payload={
                    "total_papers": 3,
                    "failed_seed_count": 0,
                    "failed_seeds": [],
                },
            ),
        ]
    )

    failed = reconcile_failed_seeds_from_events(events, completed_result_count=3)
    assert failed == []


def test_retryable_failed_seeds_empty_after_all_retries_succeed() -> None:
    events = _benchmark_events()
    events.extend(
        [
            RunEvent(
                timestamp=events[-1].timestamp,
                event_type="references_resolved",
                payload={
                    "paper_index": 2,
                    "paper_total": 3,
                    "seed_paper_ref": "Paper B",
                    "seed_paper_id": "doi:10.1/example-b",
                    "seed_paper_title": "Paper B",
                    "reference_count": 4,
                },
            ),
            RunEvent(
                timestamp=events[-1].timestamp,
                event_type="references_resolved",
                payload={
                    "paper_index": 3,
                    "paper_total": 3,
                    "seed_paper_ref": "Paper C",
                    "seed_paper_id": "doi:10.1/example-c",
                    "seed_paper_title": "Paper C",
                    "reference_count": 4,
                },
            ),
            RunEvent(
                timestamp=events[-1].timestamp,
                event_type="benchmark_completed",
                payload={
                    "total_papers": 3,
                    "failed_seed_count": 0,
                    "failed_seeds": [],
                },
            ),
        ]
    )
    manager = RunJobManager()
    job = RunJob(
        run_id="run-1",
        seed_paper="Paper A",
        seed_papers=["Paper A", "Paper B", "Paper C"],
        input_mode=InputMode.RECONSTRUCTION,
        selected_models=["deepseek/deepseek-v4-pro"],
        status=RunStatus.COMPLETED,
        results=[_completed_result(events) for _ in range(3)],
        events=events,
    )

    class _Settings:
        log_output_dir = __import__("pathlib").Path("/tmp/nonexistent-ai-professor-logs")

    assert manager._compute_continuable(job, _Settings()) is False
    assert manager._retryable_failed_seeds(job, _Settings()) == []


def _completed_result(events: list[RunEvent]) -> PipelineResult:
    return PipelineResult(
        run_id="run-1",
        started_at=events[0].timestamp,
        seed_paper_id="doi:10.1/example",
        seed_paper_title="Paper A",
        seed_query="Paper A",
        input_mode=InputMode.RECONSTRUCTION,
        reference_count=5,
        participants={"deepseek-v4-pro": "deepseek/deepseek-v4-pro"},
        sessions=[],
        candidate_pool=[],
        tournament_matches=[],
    )


def test_build_failed_seeds_retry_checkpoint_applies_overrides() -> None:
    events = _benchmark_events()
    completed = [_completed_result(events)]
    checkpoint = build_failed_seeds_retry_checkpoint(
        "run-1",
        events=events,
        completed_results=completed,
        seed_overrides={"Paper C": "local:uploaded-c"},
    )
    assert checkpoint is not None
    assert can_resume(checkpoint)
    assert checkpoint.benchmark_remaining_seeds == ["Paper B", "local:uploaded-c"]
    assert len(checkpoint.benchmark_completed_results) == 1
    assert checkpoint.benchmark_completed_results[0].seed_paper_title == "Paper A"


def test_apply_seed_overrides_to_checkpoint() -> None:
    events = _benchmark_events()
    completed = [_completed_result(events)]
    checkpoint = build_failed_seeds_retry_checkpoint(
        "run-1",
        events=events,
        completed_results=completed,
    )
    assert checkpoint is not None
    updated = apply_seed_overrides_to_checkpoint(
        checkpoint,
        {"Paper B": "local:uploaded-b"},
    )
    assert updated.benchmark_remaining_seeds == ["local:uploaded-b", "Paper C"]


def test_build_failed_seeds_retry_checkpoint_filters_seed_refs() -> None:
    events = _benchmark_events()
    completed = [_completed_result(events)]
    checkpoint = build_failed_seeds_retry_checkpoint(
        "run-1",
        events=events,
        completed_results=completed,
        seed_refs=["Paper B"],
    )
    assert checkpoint is not None
    assert checkpoint.benchmark_remaining_seeds == ["Paper B"]
    assert checkpoint.benchmark_retry_original_refs == ["Paper B"]
    assert len(checkpoint.benchmark_failed_seeds) == 2
    assert checkpoint.benchmark_failed_seeds[1]["seed_paper_ref"] == "Paper C"


def test_deferred_failed_seeds_for_retry_keeps_unattempted_failures() -> None:
    prior = [
        {"paper_index": 2, "seed_paper_ref": "Paper B", "error": "fail B"},
        {"paper_index": 3, "seed_paper_ref": "Paper C", "error": "fail C"},
    ]
    deferred = deferred_failed_seeds_for_retry(prior, ["Paper B"])
    assert len(deferred) == 1
    assert deferred[0]["seed_paper_ref"] == "Paper C"


def test_compute_continuable_for_completed_benchmark_with_failures() -> None:
    manager = RunJobManager()
    events = _benchmark_events()
    job = RunJob(
        run_id="run-1",
        seed_paper="Paper A",
        seed_papers=["Paper A", "Paper B", "Paper C"],
        input_mode=InputMode.RECONSTRUCTION,
        selected_models=["deepseek/deepseek-v4-pro"],
        status=RunStatus.COMPLETED,
        results=[_completed_result(events)],
        events=events,
    )

    class _Settings:
        log_output_dir = __import__("pathlib").Path("/tmp/nonexistent-ai-professor-logs")

    assert manager._compute_continuable(job, _Settings()) is True
    retryable = manager._retryable_failed_seeds(job, _Settings())
    assert len(retryable) == 2
    assert retryable[0].seed_paper_ref == "Paper B"


def test_skip_failed_seeds_clears_retryable(tmp_path) -> None:
    manager = RunJobManager()
    events = _benchmark_events()
    job = RunJob(
        run_id="run-skip-1",
        seed_paper="Paper A",
        seed_papers=["Paper A", "Paper B", "Paper C"],
        input_mode=InputMode.RECONSTRUCTION,
        selected_models=["deepseek/deepseek-v4-pro"],
        status=RunStatus.COMPLETED,
        results=[_completed_result(events)],
        events=list(events),
    )
    with manager._lock:
        manager._jobs[job.run_id] = job

    class _Settings:
        log_output_dir = tmp_path
        large_artifacts_output_dir = tmp_path / "artifacts"
        large_output_threshold_bytes = 1_000_000

    updated = manager.skip_failed_seeds(
        job.run_id,
        seed_refs=["Paper B"],
        settings=_Settings(),
    )
    assert updated.status == RunStatus.COMPLETED
    retryable = manager._retryable_failed_seeds(job, _Settings())
    assert len(retryable) == 1
    assert retryable[0].seed_paper_ref == "Paper C"
    assert any(event.event_type == "seed_paper_skipped" for event in job.events)

    manager.skip_failed_seeds(job.run_id, settings=_Settings())
    assert manager._retryable_failed_seeds(job, _Settings()) == []
    assert manager._compute_continuable(job, _Settings()) is False


def test_build_failed_seeds_retry_checkpoint_replacement_override() -> None:
    events = _benchmark_events()
    completed = [_completed_result(events)]
    checkpoint = build_failed_seeds_retry_checkpoint(
        "run-1",
        events=events,
        completed_results=completed,
        seed_overrides={
            "Paper B": "Electrodeposited self-assembled molecules for perovskite photovoltaics",
        },
        seed_refs=["Paper B"],
    )
    assert checkpoint is not None
    assert checkpoint.benchmark_remaining_seeds == [
        "Electrodeposited self-assembled molecules for perovskite photovoltaics"
    ]
    assert checkpoint.benchmark_retry_original_refs == ["Paper B"]
