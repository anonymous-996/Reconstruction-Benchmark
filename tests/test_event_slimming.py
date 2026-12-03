"""Tests for API event slimming and session rounds lookup."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from ai_professor.jobs.manager import RunJobManager
from ai_professor.jobs.models import RunEvent, RunJob, RunStatus
from ai_professor.models.schemas import PipelineResult


def test_slim_events_strips_session_rounds():
    events = [
        RunEvent(
            event_type="session_completed",
            payload={
                "session_id": "sess-1",
                "proposer": "gpt-5",
                "rounds": [{"round_index": 1, "reviewer_reports": [{"reviewer": "a"}]}],
                "initial_idea": {"title": "Initial", "summary": "x" * 1000},
                "final_idea": {"title": "Final", "summary": "done"},
            },
        ),
        RunEvent(event_type="run_completed", payload={"paper_count": 1}),
    ]

    slimmed = RunJobManager._slim_events_for_api(events)
    session = slimmed[0].payload

    assert "rounds" not in session
    assert session["rounds_count"] == 1
    assert "initial_idea" not in session
    assert session["final_idea"]["title"] == "Final"
    assert slimmed[1].payload == {"paper_count": 1}


def test_get_job_for_stream_includes_llm_events():
    manager = RunJobManager()
    now = datetime.now(timezone.utc)
    manager._jobs["stream-run"] = RunJob(
        run_id="stream-run",
        seed_paper="arxiv:1",
        status=RunStatus.RUNNING,
        events=[
            RunEvent(
                timestamp=now,
                event_type="idea_generated",
                payload={"proposer": "gpt-5"},
            ),
            RunEvent(
                timestamp=now,
                event_type="llm_stream_start",
                payload={"stream_id": "s1", "label": "Tournament"},
            ),
            RunEvent(
                timestamp=now,
                event_type="llm_token",
                payload={"stream_id": "s1", "token": "hello"},
            ),
        ],
    )

    api_job = manager.get_job("stream-run")
    stream_job = manager.get_job_for_stream("stream-run")

    assert api_job is not None
    assert stream_job is not None
    assert [event.event_type for event in api_job.events] == ["idea_generated"]
    assert [event.event_type for event in stream_job.events] == [
        "idea_generated",
        "llm_stream_start",
        "llm_token",
    ]


def test_get_stream_delta_returns_only_new_events():
    manager = RunJobManager()
    now = datetime.now(timezone.utc)
    manager._jobs["delta-run"] = RunJob(
        run_id="delta-run",
        seed_paper="arxiv:1",
        status=RunStatus.RUNNING,
        events=[
            RunEvent(timestamp=now, event_type="run_started", payload={"a": 1}),
            RunEvent(timestamp=now, event_type="llm_token", payload={"token": "hi"}),
            RunEvent(timestamp=now, event_type="idea_generated", payload={"b": 2}),
        ],
    )

    full = manager.get_stream_delta("delta-run", 0)
    assert full is not None
    assert full.total_events == 3
    assert [event.event_type for event in full.events] == [
        "run_started",
        "llm_token",
        "idea_generated",
    ]
    assert full.status is RunStatus.RUNNING
    assert full.has_result is False

    tail = manager.get_stream_delta("delta-run", 2)
    assert tail is not None
    assert tail.total_events == 3
    assert [event.event_type for event in tail.events] == ["idea_generated"]

    caught_up = manager.get_stream_delta("delta-run", 3)
    assert caught_up is not None
    assert caught_up.events == []
    assert caught_up.total_events == 3


def test_get_stream_delta_slims_session_events_and_isolates_copies():
    manager = RunJobManager()
    now = datetime.now(timezone.utc)
    original_payload = {
        "session_id": "sess-1",
        "rounds": [{"round_index": 1}],
        "initial_idea": {"title": "Initial", "summary": "x" * 1000},
        "final_idea": {"title": "Final", "summary": "done"},
    }
    manager._jobs["delta-slim"] = RunJob(
        run_id="delta-slim",
        seed_paper="arxiv:1",
        status=RunStatus.RUNNING,
        events=[RunEvent(timestamp=now, event_type="session_completed", payload=original_payload)],
    )

    delta = manager.get_stream_delta("delta-slim", 0)
    assert delta is not None
    session = delta.events[0].payload
    assert "rounds" not in session
    assert session["rounds_count"] == 1
    assert "initial_idea" not in session
    # The returned event is a deep copy, so mutating it never touches stored state.
    session["final_idea"]["title"] = "Mutated"
    assert manager._jobs["delta-slim"].events[0].payload["final_idea"]["title"] == "Final"


def test_get_stream_delta_missing_run_returns_none():
    manager = RunJobManager()
    assert manager.get_stream_delta("nope", 0) is None


def test_wait_for_event_signals_and_cleans_subscribers():
    manager = RunJobManager()
    now = datetime.now(timezone.utc)
    manager._jobs["wait-run"] = RunJob(
        run_id="wait-run",
        seed_paper="arxiv:1",
        status=RunStatus.RUNNING,
        events=[RunEvent(timestamp=now, event_type="run_started", payload={})],
    )
    manager._subscribers.setdefault("wait-run", [])

    # An event already exists past index 0, so this returns immediately.
    assert manager.wait_for_event("wait-run", 0, timeout=0.1) is True
    # No leaked subscriber conditions remain.
    assert manager._subscribers["wait-run"] == []

    # Times out with no new event, still cleans up and reports run exists.
    assert manager.wait_for_event("wait-run", 1, timeout=0.05) is True
    assert manager._subscribers["wait-run"] == []

    assert manager.wait_for_event("gone", 0, timeout=0.05) is False


def test_get_session_rounds_from_result():
    manager = RunJobManager()
    result = PipelineResult.model_validate(
        json.loads(
            (  # use a real summary if present
                __import__("pathlib").Path("logs/20260612T163330Z-d10c1b/summary.json").read_text(
                    encoding="utf-8"
                )
                if __import__("pathlib").Path("logs/20260612T163330Z-d10c1b/summary.json").exists()
                else json.dumps(
                    {
                        "run_id": "test",
                        "seed_paper_id": "arxiv:1",
                        "sessions": [
                            {
                                "session_id": "sess-abc",
                                "proposer": "a",
                                "reviewers": [],
                                "seed_paper_id": "arxiv:1",
                                "initial_idea": {
                                    "title": "t",
                                    "summary": "s",
                                    "problem_gap": "p",
                                    "proposed_approach": "a",
                                    "expected_contribution": "c",
                                },
                                "final_idea": {
                                    "title": "t",
                                    "summary": "s",
                                    "problem_gap": "p",
                                    "proposed_approach": "a",
                                    "expected_contribution": "c",
                                },
                                "rounds": [
                                    {
                                        "round_index": 1,
                                        "idea_snapshot": {
                                            "title": "t",
                                            "summary": "s",
                                            "problem_gap": "p",
                                            "proposed_approach": "a",
                                            "expected_contribution": "c",
                                        },
                                        "search_evidence": [],
                                        "reviewer_reports": [],
                                    }
                                ],
                                "gate_ballots": [],
                                "passed_gate": True,
                                "aggregate_importance": "high",
                            }
                        ],
                        "candidate_pool": [],
                        "tournament_matches": [],
                    }
                )
            )
        )
    )
    session_id = result.sessions[0].session_id
    manager._jobs["test-run"] = RunJob(
        run_id="test-run",
        seed_paper="arxiv:1",
        results=[result],
        status=RunStatus.COMPLETED,
    )

    rounds = manager.get_session_rounds("test-run", session_id)
    assert rounds is not None
    assert len(rounds) >= 1
    assert rounds[0]["round_index"] == 1


def test_attach_audit_events_loads_multi_paper_subdirs(tmp_path) -> None:
    run_dir = tmp_path / "20260101T000000Z-abc123"
    for index in range(3):
        paper_dir = run_dir / f"p{index}"
        paper_dir.mkdir(parents=True)
        audit_path = paper_dir / "audit.jsonl"
        audit_path.write_text(
            json.dumps(
                {
                    "timestamp": f"2026-01-01T00:00:{index:02d}+00:00",
                    "event_type": "run_started",
                    "payload": {"seed_paper_title": f"Paper {index}"},
                }
            )
            + "\n",
            encoding="utf-8",
        )

    job = RunJob(run_id=run_dir.name, seed_paper="local:1", status=RunStatus.COMPLETED)
    RunJobManager._attach_audit_events(job, run_dir)

    assert len(job.events) == 3
    assert [event.payload["seed_paper_title"] for event in job.events] == [
        "Paper 0",
        "Paper 1",
        "Paper 2",
    ]
