"""Tests for judge position bias flags on completed runs."""

from __future__ import annotations

from ai_professor.jobs.manager import RunJobManager
from ai_professor.jobs.models import RunEvent, RunJob, RunStatus
from ai_professor.models.schemas import PipelineResult, TournamentBallot, TournamentMatchResult


def _biased_match() -> TournamentMatchResult:
    return TournamentMatchResult(
        candidate_a_session_id="sess-a",
        candidate_b_session_id="sess-b",
        winner_session_id="sess-a",
        rationale="done",
        ballots=[
            TournamentBallot(
                judge="deepseek-v4-pro",
                candidate_a_session_id="sess-a",
                candidate_b_session_id="sess-b",
                winner_session_id="sess-a",
                rationale="a",
                presentation_order="A/B",
            ),
            TournamentBallot(
                judge="deepseek-v4-pro",
                candidate_a_session_id="sess-b",
                candidate_b_session_id="sess-a",
                winner_session_id="sess-b",
                rationale="b",
                presentation_order="B/A",
            ),
        ],
    )


def _clean_match() -> TournamentMatchResult:
    return TournamentMatchResult(
        candidate_a_session_id="sess-c",
        candidate_b_session_id="sess-d",
        winner_session_id="sess-c",
        rationale="done",
        ballots=[
            TournamentBallot(
                judge="gpt-5-5",
                candidate_a_session_id="sess-c",
                candidate_b_session_id="sess-d",
                winner_session_id="sess-c",
                rationale="a",
                presentation_order="A/B",
            ),
            TournamentBallot(
                judge="gpt-5-5",
                candidate_a_session_id="sess-d",
                candidate_b_session_id="sess-c",
                winner_session_id="sess-c",
                rationale="b",
                presentation_order="B/A",
            ),
        ],
    )


def _completed_job(
    *,
    events: list[RunEvent] | None = None,
    tournament_matches: list[TournamentMatchResult] | None = None,
) -> RunJob:
    result = PipelineResult.model_validate(
        {
            "seed_paper_id": "paper-1",
            "sessions": [],
            "candidate_pool": ["sess-a", "sess-b"],
            "tournament_matches": [match.model_dump() for match in (tournament_matches or [])],
        }
    )
    return RunJob(
        run_id="test-run",
        seed_paper="arxiv:1",
        status=RunStatus.COMPLETED,
        result=result,
        results=[result],
        events=events or [],
    )


def test_job_judge_position_bias_uses_deduped_events_after_resume() -> None:
    job = _completed_job(
        events=[
            RunEvent(
                event_type="tournament_match",
                payload={"match": _biased_match().model_dump()},
            ),
            RunEvent(event_type="run_failed", payload={}),
            RunEvent(event_type="run_continued", payload={}),
            RunEvent(
                event_type="tournament_match",
                payload={"match": _clean_match().model_dump()},
            ),
        ],
        tournament_matches=[_clean_match()],
    )

    assert RunJobManager._job_judge_position_bias(job) is False


def test_job_judge_position_bias_true_when_successful_attempt_has_bias() -> None:
    job = _completed_job(
        events=[
            RunEvent(
                event_type="tournament_match",
                payload={"match": _clean_match().model_dump()},
            ),
            RunEvent(event_type="run_failed", payload={}),
            RunEvent(event_type="run_continued", payload={}),
            RunEvent(
                event_type="tournament_match",
                payload={"match": _biased_match().model_dump()},
            ),
        ],
        tournament_matches=[_biased_match()],
    )

    assert RunJobManager._job_judge_position_bias(job) is True


def test_job_summary_includes_judge_position_bias() -> None:
    job = _completed_job(
        events=[
            RunEvent(
                event_type="tournament_match",
                payload={"match": _biased_match().model_dump()},
            ),
        ],
    )

    summary = RunJobManager._job_to_summary(job)

    assert summary.judge_position_bias is True
