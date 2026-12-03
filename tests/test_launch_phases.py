"""Tests for reconstruction launch phases (precheck + resolve)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ai_professor.jobs.exceptions import RunCancelledError
from ai_professor.jobs.launch_phases import (
    needs_reconstruction_launch_phases,
    run_reconstruction_launch_phases,
)
from ai_professor.models.enums import InputMode
from ai_professor.models.schemas import PaperRecord
from ai_professor.pipeline.checkpoint import (
    RunCheckpoint,
    build_launch_checkpoint_from_events,
    can_resume,
    load_checkpoint,
)
from ai_professor.jobs.models import RunEvent


def _settings(tmp_path: Path):
    settings = MagicMock()
    settings.log_output_dir = tmp_path
    settings.data_output_dir = tmp_path
    settings.model_registry = {"gpt": "openai/gpt-test"}
    return settings


def _paper(title: str = "Example") -> PaperRecord:
    return PaperRecord(
        paper_id="doi:10.1234/example",
        title=title,
        abstract="Abstract",
        authors=["A"],
        published="2024-01-01",
        url="https://doi.org/10.1234/example",
        source="crossref",
    )


def test_needs_launch_phases_for_fresh_reconstruction() -> None:
    assert needs_reconstruction_launch_phases(
        InputMode.RECONSTRUCTION,
        None,
        is_reconstruction_mode=lambda value: value == InputMode.RECONSTRUCTION,
    )


def test_can_resume_launch_checkpoint() -> None:
    checkpoint = RunCheckpoint(
        run_id="r1",
        seed_query="a",
        seed_paper_id="launch",
        model_registry={},
        proposer_order=["m"],
        launch_phase="precheck",
        launch_all_seeds=["a", "b"],
        launch_precheck_results=[{"seed_ref": "a", "ready": True}],
    )
    assert can_resume(checkpoint) is True


def test_run_launch_phases_resumes_precheck(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    events: list[tuple[str, dict]] = []

    def append_event(run_id, event_type, payload, **kwargs):
        events.append((event_type, payload))

    resume = RunCheckpoint(
        run_id="r1",
        seed_query="Paper A",
        seed_paper_id="launch",
        model_registry={"m": "m"},
        proposer_order=["m"],
        launch_phase="precheck",
        launch_all_seeds=["Paper A", "Paper B"],
        launch_precheck_results=[
            {
                "seed_ref": "Paper A",
                "ready": True,
                "title": "Paper A",
                "issues": [],
            }
        ],
    )

    ready_result = {
        "seed_ref": "Paper B",
        "ready": True,
        "title": "Paper B",
        "issues": [],
    }

    with (
        patch(
            "ai_professor.jobs.launch_phases.precheck_seed_paper",
            return_value=ready_result,
        ) as precheck_mock,
        patch(
            "ai_professor.jobs.launch_phases.resolve_seed_paper",
            side_effect=lambda ref, settings=None: _paper(title=f"Title {ref}"),
        ),
    ):
        ready, titles = run_reconstruction_launch_phases(
            run_id="r1",
            seed_papers=["Paper A", "Paper B"],
            model_ids=["m"],
            settings=settings,
            resume=resume,
            seed_csv_id="csv123",
            seed_csv_filename="nature_chemistry.csv",
            is_cancel_requested=lambda: False,
            append_event=append_event,
            update_job=lambda *args, **kwargs: None,
        )

    assert precheck_mock.call_count == 1
    assert ready == ["Paper A", "Paper B"]
    assert titles == ["Title Paper A", "Title Paper B"]
    assert any(kind == "seed_precheck_completed" for kind, _ in events)
    assert any(kind == "seed_resolve_completed" for kind, _ in events)
    started = next(payload for kind, payload in events if kind == "seed_precheck_started")
    assert started["seed_csv_id"] == "csv123"
    assert started["seed_csv_filename"] == "nature_chemistry.csv"
    saved = load_checkpoint(tmp_path / "r1")
    assert saved is not None
    assert saved.launch_phase == "ready"
    assert saved.seed_csv_id == "csv123"
    assert saved.seed_csv_filename == "nature_chemistry.csv"


def test_run_launch_phases_cancel_saves_progress(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    calls = {"n": 0}

    def cancel_after_one() -> bool:
        return calls["n"] >= 1

    def fake_precheck(seed_ref, **kwargs):
        calls["n"] += 1
        return {"seed_ref": seed_ref, "ready": True, "title": seed_ref, "issues": []}

    with patch("ai_professor.jobs.launch_phases.precheck_seed_paper", side_effect=fake_precheck):
        with pytest.raises(RunCancelledError):
            run_reconstruction_launch_phases(
                run_id="r2",
                seed_papers=["A", "B", "C"],
                model_ids=["m"],
                settings=settings,
                is_cancel_requested=cancel_after_one,
                append_event=lambda *a, **k: None,
                update_job=lambda *a, **k: None,
            )

    saved = load_checkpoint(tmp_path / "r2")
    assert saved is not None
    assert saved.launch_phase == "precheck"
    assert len(saved.launch_precheck_results) == 1


def test_build_launch_checkpoint_from_events() -> None:
    events = [
        RunEvent(
            event_type="seed_precheck_started",
            payload={"seed_papers": ["A", "B"], "total": 2},
        ),
        RunEvent(
            event_type="seed_precheck_checked",
            payload={"result": {"seed_ref": "A", "ready": True}},
        ),
    ]
    checkpoint = build_launch_checkpoint_from_events(
        "r3",
        events,
        seed_papers=["A", "B"],
        model_ids=["m"],
    )
    assert checkpoint is not None
    assert checkpoint.launch_phase == "precheck"
    assert len(checkpoint.launch_precheck_results) == 1
