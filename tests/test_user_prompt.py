"""Tests for optional user prompt steering research ideation."""

from ai_professor.agents.proposer import _format_user_direction
from ai_professor.jobs.models import StartRunRequest


def test_start_run_request_accepts_user_prompt() -> None:
    request = StartRunRequest.model_validate(
        {
            "seed_papers": ["local:abc123"],
            "user_prompt": "  Using the Ag-Pd-C-H-O potential, what valuable problems can it solve?  ",
        }
    )
    assert request.seed_papers == ["local:abc123"]
    assert (
        request.user_prompt
        == "Using the Ag-Pd-C-H-O potential, what valuable problems can it solve?"
    )


def test_start_run_request_blank_user_prompt_becomes_none() -> None:
    request = StartRunRequest.model_validate(
        {
            "seed_papers": ["local:abc123"],
            "user_prompt": "   ",
        }
    )
    assert request.user_prompt is None


def test_format_user_direction_empty() -> None:
    assert _format_user_direction(None) == ""
    assert _format_user_direction("") == ""
    assert _format_user_direction("   ") == ""


def test_format_user_direction_includes_prompt() -> None:
    text = _format_user_direction("Focus on catalysis applications.")
    assert "User direction:" in text
    assert "Focus on catalysis applications." in text
    assert "Incorporate this user direction" in text
