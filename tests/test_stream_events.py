"""Tests for resumed stream event deduplication."""

from __future__ import annotations

from ai_professor.jobs.models import RunEvent
from ai_professor.jobs.stream_events import (
    dedupe_resumed_stream_events,
    is_multi_agent_reconstruction_event_stream,
)


def _event(event_type: str, **payload) -> RunEvent:
    return RunEvent(event_type=event_type, payload=payload)


def test_dedupe_resumed_stream_events_drops_pre_resume_tournament_and_hindsight() -> None:
    events = [
        _event("hindsight_scored"),
        _event("tournament_started"),
        _event("tournament_match"),
        _event("run_failed"),
        _event("run_continued"),
        _event("run_started"),
        _event("hindsight_scored"),
        _event("tournament_match"),
        _event("run_completed"),
    ]

    deduped = dedupe_resumed_stream_events(events)

    assert [event.event_type for event in deduped] == [
        "run_failed",
        "run_continued",
        "run_started",
        "hindsight_scored",
        "tournament_match",
        "run_completed",
    ]


def test_dedupe_resumed_stream_events_keeps_latest_tournament_block_without_resume() -> None:
    events = [
        _event("tournament_started"),
        _event("tournament_match"),
        _event("tournament_started"),
        _event("tournament_match"),
        _event("run_completed"),
    ]

    deduped = dedupe_resumed_stream_events(events)

    assert [event.event_type for event in deduped] == [
        "tournament_started",
        "tournament_match",
        "run_completed",
    ]


def test_dedupe_keeps_all_multi_agent_slot_tournaments() -> None:
    events = [
        _event(
            "run_started",
            input_mode="reconstruction",
            reconstruction_mode="multi_agent",
        ),
        _event("tournament_started", candidates=[{"session_id": "a", "proposer": "gpt"}]),
        _event("tournament_match"),
        _event("tournament_started", candidates=[{"session_id": "b", "proposer": "claude"}]),
        _event("tournament_match"),
        _event("run_completed"),
    ]

    assert is_multi_agent_reconstruction_event_stream(events)
    deduped = dedupe_resumed_stream_events(events)
    assert [event.event_type for event in deduped] == [
        "run_started",
        "tournament_started",
        "tournament_match",
        "tournament_started",
        "tournament_match",
        "run_completed",
    ]


def test_multi_agent_detected_from_slot_events_without_run_started() -> None:
    events = [
        _event("multi_agent_slot_started", slot_index=1),
        _event("tournament_started"),
        _event("tournament_match"),
        _event("tournament_started"),
        _event("tournament_match"),
    ]
    assert is_multi_agent_reconstruction_event_stream(events)
    assert len(dedupe_resumed_stream_events(events)) == len(events)


def test_dedupe_tolerates_run_started_without_input_mode() -> None:
    """Legacy jobs may omit input_mode; listing runs must not crash."""
    events = [
        _event("run_started"),  # no input_mode / reconstruction_mode
        _event("tournament_started"),
        _event("tournament_match"),
        _event("tournament_started"),
        _event("tournament_match"),
        _event("run_completed"),
    ]

    assert not is_multi_agent_reconstruction_event_stream(events)
    deduped = dedupe_resumed_stream_events(events)
    assert [event.event_type for event in deduped] == [
        "run_started",
        "tournament_started",
        "tournament_match",
        "run_completed",
    ]
