"""Tests for run checkpoint reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

from ai_professor.jobs.models import RunEvent
from ai_professor.pipeline.checkpoint import (
    build_benchmark_checkpoint_from_events,
    build_checkpoint_from_events,
    can_resume,
)


def _events_from_failed_json(path: Path) -> list[RunEvent]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [RunEvent.model_validate(event) for event in payload.get("events") or []]


def test_build_checkpoint_from_failed_run():
    failed_path = Path("logs/20260615T053233Z-746cae/failed.json")
    if not failed_path.exists():
        return

    events = _events_from_failed_json(failed_path)
    checkpoint = build_checkpoint_from_events("20260615T053233Z-746cae", events)
    assert checkpoint is not None
    assert can_resume(checkpoint)
    assert len(checkpoint.completed_sessions) == 1
    assert checkpoint.completed_sessions[0].proposer == "claude-opus-4-8"
    assert checkpoint.partial_session is not None
    assert checkpoint.partial_session.proposer == "gpt-5-5"
    assert checkpoint.partial_session.phase == "gate"
    assert checkpoint.partial_session.gate_ballots == []


def test_can_resume_requires_progress():
    events = [
        RunEvent(
            event_type="run_started",
            payload={
                "seed_paper_id": "arxiv:123",
                "seed_query": "test",
                "participants": {"a": "m/a", "b": "m/b", "c": "m/c", "d": "m/d"},
            },
        )
    ]
    checkpoint = build_checkpoint_from_events("run-1", events)
    assert checkpoint is None


def test_build_checkpoint_from_reconstruction_events() -> None:
    events = [
        RunEvent(
            event_type="run_started",
            payload={
                "input_mode": "reconstruction",
                "seed_paper_id": "local:abc",
                "seed_query": "local:abc",
                "seed_paper_title": "Seed",
                "participants": {
                    "a": "m/a",
                    "b": "m/b",
                    "c": "m/c",
                    "d": "m/d",
                },
                "proposer_order": ["a", "b", "c", "d"],
            },
        ),
        RunEvent(
            event_type="reconstruction_judged",
            payload={
                "proposer": "a",
                "match_rate": 1.0,
                "match_count": 1,
                "reconstruction": {
                    "hypotheses": [
                        {
                            "title": "Hypothesis A",
                            "summary": "summary",
                            "problem_gap": "gap",
                            "proposed_approach": "approach",
                            "expected_contribution": "contrib",
                        }
                    ],
                    "selected_proxy": {
                        "title": "Hypothesis A",
                        "summary": "summary",
                        "problem_gap": "gap",
                        "proposed_approach": "approach",
                        "expected_contribution": "contrib",
                    },
                },
            },
        ),
    ]
    checkpoint = build_checkpoint_from_events("run-recon", events)
    assert checkpoint is None


def test_build_benchmark_checkpoint_from_failed_batch_run() -> None:
    failed_path = Path("logs/20260706T140751Z-09f09a/failed.json")
    if not failed_path.exists():
        return

    events = _events_from_failed_json(failed_path)
    checkpoint = build_benchmark_checkpoint_from_events("20260706T140751Z-09f09a", events)
    assert checkpoint is not None
    assert can_resume(checkpoint)
    assert len(checkpoint.benchmark_completed_results) == 6
    assert len(checkpoint.benchmark_remaining_seeds) == 2
    assert checkpoint.benchmark_remaining_seeds[0].startswith("FLIP2:")


def test_append_and_interrupted_checkpoints_preserve_multi_agent_mode() -> None:
    from datetime import datetime, timezone

    from ai_professor.models.enums import InputMode, ReconstructionMode
    from ai_professor.models.schemas import (
        PipelineResult,
        ReconstructionBenchmarkCase,
        ReconstructionResult,
    )
    from ai_professor.pipeline.checkpoint import (
        build_append_seeds_checkpoint,
        build_interrupted_append_checkpoint_from_events,
        resolve_reconstruction_mode_for_checkpoint,
    )

    now = datetime.now(timezone.utc)
    ma_case = ReconstructionBenchmarkCase(
        proposer="multi-agent",
        proposer_model_id="multi-agent",
        reconstruction=ReconstructionResult(hypotheses=[]),
        verdicts=[],
        match_rate=0.0,
        match_count=0,
    )
    completed = [
        PipelineResult(
            run_id="run-ma",
            started_at=now,
            seed_paper_id="doi:1",
            seed_paper_title="Paper One",
            seed_query="Paper One",
            input_mode=InputMode.RECONSTRUCTION,
            reconstruction_mode=ReconstructionMode.MULTI_AGENT,
            participants={"a": "m/a", "b": "m/b", "c": "m/c", "d": "m/d"},
            sessions=[],
            candidate_pool=[],
            tournament_matches=[],
            winner_session_id=None,
            benchmark_cases=[ma_case],
        )
    ]
    events = [
        RunEvent(
            event_type="run_started",
            payload={
                "input_mode": "reconstruction",
                "reconstruction_mode": "multi_agent",
                "seed_papers": ["Paper One", "Paper Two"],
                "participants": {"a": "m/a", "b": "m/b", "c": "m/c", "d": "m/d"},
                "proposer_order": ["a", "b", "c", "d"],
                "judge_model_ids": ["m/a", "m/b", "m/c", "m/d"],
            },
        ),
        RunEvent(
            event_type="run_continued",
            payload={
                "input_mode": "reconstruction",
                "completed_papers": 1,
                "remaining_papers": 1,
                "total_papers": 2,
                "seed_papers": ["Paper One", "Paper Two"],
                "participants": {"a": "m/a", "b": "m/b", "c": "m/c", "d": "m/d"},
                "proposer_order": ["a", "b", "c", "d"],
                "judge_model_ids": ["m/a", "m/b", "m/c", "m/d"],
                "append_mode": True,
            },
        ),
    ]

    assert (
        resolve_reconstruction_mode_for_checkpoint(
            events=events, completed_results=completed
        )
        == ReconstructionMode.MULTI_AGENT
    )

    append_ckpt = build_append_seeds_checkpoint(
        "run-ma",
        existing_seed_papers=["Paper One"],
        events=events,
        completed_results=completed,
        new_seed_papers=["Paper Two"],
    )
    assert append_ckpt is not None
    assert append_ckpt.reconstruction_mode == ReconstructionMode.MULTI_AGENT
    assert append_ckpt.benchmark_remaining_seeds == ["Paper Two"]

    interrupted = build_interrupted_append_checkpoint_from_events(
        "run-ma",
        events=events,
        completed_results=completed,
    )
    assert interrupted is not None
    assert interrupted.reconstruction_mode == ReconstructionMode.MULTI_AGENT
    assert interrupted.benchmark_remaining_seeds == ["Paper Two"]
