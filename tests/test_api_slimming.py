"""Tests for API payload slimming."""

from __future__ import annotations

from datetime import datetime, timezone

from ai_professor.jobs.api_slimming import (
    build_api_run_job,
    slim_pipeline_result_for_api,
    slim_session_rounds_for_api,
)
from ai_professor.jobs.manager import RunJobManager
from ai_professor.jobs.models import RunEvent, RunJob, RunStatus
from ai_professor.models.enums import InputMode
from ai_professor.models.schemas import BlindReconstructionScore, PipelineResult, ResearchIdea


def test_slim_pipeline_result_strips_rounds_and_tournament_matches():
    result = PipelineResult.model_validate(
        {
            "run_id": "test",
            "seed_paper_id": "arxiv:1",
            "evaluation_mode": "x",
            "x_thread": {
                "posts": [
                    {"index": 1, "role": "context", "text": "Seed did X."},
                    {"index": 2, "role": "idea", "text": "We propose Y."},
                    {"index": 3, "role": "why_how", "text": "It matters for Z."},
                ],
                "character_counts": [11, 14, 18],
                "char_limit": 280,
            },
            "sessions": [
                {
                    "session_id": "sess-1",
                    "proposer": "gpt-5",
                    "reviewers": ["a"],
                    "seed_paper_id": "arxiv:1",
                    "initial_idea": {
                        "title": "Initial",
                        "summary": "initial summary",
                        "problem_gap": "gap",
                        "proposed_approach": "approach",
                        "expected_contribution": "contrib",
                    },
                    "final_idea": {
                        "title": "Final",
                        "summary": "final summary",
                        "problem_gap": "gap2",
                        "proposed_approach": "approach2",
                        "expected_contribution": "contrib2",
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
            "candidate_pool": ["sess-1"],
            "tournament_matches": [{"candidate_a_session_id": "a", "candidate_b_session_id": "b", "rationale": "x"}],
        }
    )

    slim = slim_pipeline_result_for_api(result)

    assert slim.tournament_matches == []
    assert slim.sessions[0].rounds == []
    assert slim.sessions[0].final_idea.title == "Final"
    assert slim.sessions[0].final_idea.summary == "final summary"
    # Empty slimmed fields are coerced from summary by ResearchIdea validators.
    assert slim.sessions[0].final_idea.problem_gap == "final summary"
    assert slim.evaluation_mode.value == "x"
    assert slim.x_thread is not None
    assert slim.x_thread.posts[1].text == "We propose Y."


def test_build_api_run_job_deduplicates_result_field():
    idea = ResearchIdea(
        title="T",
        summary="S",
        problem_gap="g",
        proposed_approach="a",
        expected_contribution="c",
    )
    result = PipelineResult.model_validate(
        {
            "run_id": "test",
            "seed_paper_id": "arxiv:1",
            "sessions": [
                {
                    "session_id": "sess-1",
                    "proposer": "gpt-5",
                    "reviewers": [],
                    "seed_paper_id": "arxiv:1",
                    "initial_idea": idea.model_dump(),
                    "final_idea": idea.model_dump(),
                    "rounds": [],
                    "gate_ballots": [],
                    "passed_gate": True,
                    "aggregate_importance": "high",
                }
            ],
            "candidate_pool": [],
            "tournament_matches": [],
        }
    )
    job = RunJob(
        run_id="test-run",
        seed_paper="arxiv:1",
        status=RunStatus.COMPLETED,
        result=result,
        results=[result],
    )

    api_job = build_api_run_job(job, events=[], continuable=False)

    assert api_job.result is None
    assert len(api_job.results) == 1
    assert api_job.results[0].sessions[0].rounds == []


def test_build_api_run_job_preserves_resolved_input_mode():
    result = PipelineResult.model_validate(
        {
            "run_id": "test",
            "seed_paper_id": "arxiv:1",
            "input_mode": "reconstruction",
            "blind_reconstruction_score": BlindReconstructionScore().model_dump(),
            "sessions": [
                {
                    "session_id": "sess-1",
                    "proposer": "gpt-5",
                    "reviewers": [],
                    "seed_paper_id": "arxiv:1",
                    "initial_idea": {
                        "title": "T",
                        "summary": "S",
                        "problem_gap": "g",
                        "proposed_approach": "a",
                        "expected_contribution": "c",
                    },
                    "final_idea": {
                        "title": "T",
                        "summary": "S",
                        "problem_gap": "g",
                        "proposed_approach": "a",
                        "expected_contribution": "c",
                    },
                    "rounds": [],
                    "gate_ballots": [],
                    "passed_gate": True,
                    "aggregate_importance": "high",
                }
            ],
            "candidate_pool": [],
            "tournament_matches": [],
        }
    )
    job = RunJob(
        run_id="test-run",
        seed_paper="arxiv:1",
        status=RunStatus.COMPLETED,
        results=[result],
    )

    api_job = build_api_run_job(
        job,
        events=[],
        continuable=False,
        input_mode=RunJobManager._resolve_job_input_mode(job),
    )

    assert api_job.input_mode == InputMode.RECONSTRUCTION
    assert api_job.results[0].input_mode == InputMode.RECONSTRUCTION
    assert api_job.results[0].blind_reconstruction_score is not None


def test_slim_session_rounds_for_api_keeps_verdicts_only():
    rounds = [
        {
            "round_index": 1,
            "reviewer_reports": [
                {
                    "reviewer": "gpt-5",
                    "novelty": {"verdict": "pass", "rationale": "long rationale"},
                    "feasibility": {"verdict": "fail"},
                    "importance": {"level": "high", "rationale": "more text"},
                }
            ],
        }
    ]

    slim = slim_session_rounds_for_api(rounds)

    assert slim[0]["round_index"] == 1
    report = slim[0]["reviewer_reports"][0]
    assert report["reviewer"] == "gpt-5"
    assert report["novelty"] == {"verdict": "pass"}
    assert report["feasibility"] == {"verdict": "fail"}
    assert report["importance"] == {"level": "high"}
    assert "rationale" not in report["novelty"]


def test_slim_events_strips_session_final_idea_fields():
    events = [
        RunEvent(
            event_type="session_completed",
            payload={
                "session_id": "sess-1",
                "proposer": "gpt-5",
                "rounds": [{"round_index": 1}],
                "initial_idea": {"title": "Initial", "summary": "x" * 1000},
                "final_idea": {
                    "title": "Final",
                    "summary": "done",
                    "problem_gap": "gap",
                    "proposed_approach": "approach",
                    "expected_contribution": "contrib",
                },
            },
        ),
    ]

    slimmed = RunJobManager._slim_events_for_api(events)
    final_idea = slimmed[0].payload["final_idea"]

    assert final_idea["title"] == "Final"
    assert final_idea["summary"] == "done"
    assert final_idea["problem_gap"] == ""
    assert final_idea["proposed_approach"] == ""


def test_get_session_rounds_returns_slim_payload():
    manager = RunJobManager()
    now = datetime.now(timezone.utc)
    result = PipelineResult.model_validate(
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
                            "reviewer_reports": [
                                {
                                    "reviewer": "r1",
                                    "novelty": {
                                        "verdict": "pass",
                                        "rationale": "long",
                                        "covered_aspects": ["a"],
                                    },
                                    "feasibility": {"verdict": "fail", "rationale": "long"},
                                    "importance": {"level": "high", "rationale": "long"},
                                }
                            ],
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
    manager._jobs["test-run"] = RunJob(
        run_id="test-run",
        seed_paper="arxiv:1",
        results=[result],
        status=RunStatus.COMPLETED,
    )

    rounds = manager.get_session_rounds("test-run", "sess-abc")

    assert rounds is not None
    report = rounds[0]["reviewer_reports"][0]
    assert report["novelty"] == {"verdict": "pass"}
    assert "rationale" not in report["novelty"]
