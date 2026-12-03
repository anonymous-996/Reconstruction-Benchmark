"""Helpers for normalizing persisted run event streams."""

from __future__ import annotations

from ai_professor.jobs.models import RunEvent
from ai_professor.models.enums import is_multi_agent_reconstruction

TOURNAMENT_STREAM_EVENT_TYPES = frozenset(
    {
        "tournament_started",
        "tournament_match",
        "tournament_round_completed",
        "tournament_bye",
    }
)


def last_event_index(events: list[RunEvent], event_type: str) -> int:
    for index in range(len(events) - 1, -1, -1):
        if events[index].event_type == event_type:
            return index
    return -1


def is_multi_agent_reconstruction_event_stream(events: list[RunEvent]) -> bool:
    """True when the stream is a Multi-agent reconstruction run (one Swiss per slot)."""
    for event in events:
        if event.event_type == "run_started":
            payload = event.payload or {}
            if is_multi_agent_reconstruction(
                payload.get("input_mode"),
                payload.get("reconstruction_mode"),
            ):
                return True
        if event.event_type in {
            "multi_agent_slot_started",
            "multi_agent_slot_completed",
            "multi_agent_hypotheses_assembled",
        }:
            return True
    return False


def dedupe_resumed_stream_events(events: list[RunEvent]) -> list[RunEvent]:
    """Drop pre-resume tournament/HindSight events; keep only the latest tournament block.

    Multi-agent reconstruction intentionally emits one Swiss tournament per hypothesis
    slot (often in parallel). Do not collapse those into a single block — that drops
    candidate maps and leaves the UI showing session UUIDs instead of model names.
    """
    if not events:
        return []

    resume_idx = last_event_index(events, "run_continued")
    if resume_idx >= 0:
        filtered: list[RunEvent] = []
        for index, event in enumerate(events):
            if index >= resume_idx:
                filtered.append(event)
                continue
            if event.event_type in TOURNAMENT_STREAM_EVENT_TYPES:
                continue
            if event.event_type == "hindsight_scored":
                continue
            filtered.append(event)
        return filtered

    # Multi-agent: keep every per-slot tournament.
    if is_multi_agent_reconstruction_event_stream(events):
        return list(events)

    start_indices = [
        index for index, event in enumerate(events) if event.event_type == "tournament_started"
    ]
    if len(start_indices) <= 1:
        return list(events)

    keep_from = start_indices[-1]
    filtered = []
    for index, event in enumerate(events):
        if event.event_type == "hindsight_scored" and index < keep_from:
            continue
        if event.event_type in TOURNAMENT_STREAM_EVENT_TYPES and index < keep_from:
            continue
        filtered.append(event)
    return filtered
