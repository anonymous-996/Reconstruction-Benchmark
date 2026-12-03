"""Slim API payloads for web run detail responses."""

from __future__ import annotations

from typing import Any

from ai_professor.evaluation.reconstruction_benchmark import refresh_benchmark_results_scores
from ai_professor.jobs.models import FailedSeedInfo, RunEvent, RunJob
from ai_professor.models.enums import EvaluationMode, InputMode
from ai_professor.models.schemas import IdeaSessionResult, PipelineResult, ResearchIdea


def slim_idea_for_api(idea: ResearchIdea) -> ResearchIdea:
    return ResearchIdea(
        title=idea.title,
        summary=idea.summary,
        problem_gap="",
        proposed_approach="",
        expected_contribution="",
        revision=idea.revision,
    )


def slim_pipeline_result_for_api(result: PipelineResult) -> PipelineResult:
    slim_sessions = [
        IdeaSessionResult(
            session_id=session.session_id,
            proposer=session.proposer,
            reviewers=session.reviewers,
            seed_paper_id=session.seed_paper_id,
            initial_idea=slim_idea_for_api(session.initial_idea),
            final_idea=slim_idea_for_api(session.final_idea),
            rounds=[],
            gate_ballots=[],
            passed_gate=session.passed_gate,
            aggregate_importance=session.aggregate_importance,
            rejected_reason=session.rejected_reason,
            hindsight=session.hindsight,
        )
        for session in result.sessions
    ]
    return PipelineResult(
        run_id=result.run_id,
        started_at=result.started_at,
        completed_at=result.completed_at,
        duration_seconds=result.duration_seconds,
        seed_paper_id=result.seed_paper_id,
        seed_paper_title=result.seed_paper_title,
        seed_query=result.seed_query,
        input_mode=result.input_mode,
        reconstruction_mode=result.reconstruction_mode,
        benchmark_ground_truth=result.benchmark_ground_truth,
        benchmark_cases=result.benchmark_cases,
        benchmark_summary=result.benchmark_summary,
        reference_count=result.reference_count,
        reconstruction=result.reconstruction,
        blind_reconstruction_score=result.blind_reconstruction_score,
        participants=result.participants,
        sessions=slim_sessions,
        candidate_pool=result.candidate_pool,
        tournament_matches=[],
        winner_session_id=result.winner_session_id,
        evaluation_mode=result.evaluation_mode,
        cutoff_date=result.cutoff_date,
        hindsight_ground_truth_days=result.hindsight_ground_truth_days,
        x_thread=result.x_thread,
    )


def slim_session_rounds_for_api(rounds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    slimmed: list[dict[str, Any]] = []
    for round_record in rounds:
        reports: list[dict[str, Any]] = []
        for report in round_record.get("reviewer_reports") or []:
            novelty = report.get("novelty") or {}
            feasibility = report.get("feasibility") or {}
            importance = report.get("importance") or {}
            reports.append(
                {
                    "reviewer": report.get("reviewer"),
                    "novelty": {"verdict": novelty.get("verdict")},
                    "feasibility": {"verdict": feasibility.get("verdict")},
                    "importance": {"level": importance.get("level")},
                }
            )
        slimmed.append(
            {
                "round_index": round_record.get("round_index"),
                "reviewer_reports": reports,
            }
        )
    return slimmed


def build_api_run_job(
    job: RunJob,
    *,
    events: list[RunEvent],
    continuable: bool,
    retryable_failed_seeds: list[FailedSeedInfo] | None = None,
    judge_position_bias: bool | None = None,
    input_mode: InputMode | None = None,
) -> RunJob:
    """Build a lightweight API response without deep-copying full pipeline data."""
    results = list(job.results) or ([job.result] if job.result is not None else [])
    refreshed_results = refresh_benchmark_results_scores(results) if results else []
    primary = refreshed_results[0] if refreshed_results else None
    evaluation_mode = (
        primary.evaluation_mode
        if primary is not None and primary.evaluation_mode != EvaluationMode.DEFAULT
        else job.evaluation_mode
    )
    cutoff_date = primary.cutoff_date if primary and primary.cutoff_date else job.cutoff_date
    hindsight_ground_truth_days = (
        primary.hindsight_ground_truth_days
        if primary and primary.hindsight_ground_truth_days is not None
        else job.hindsight_ground_truth_days
    )
    return RunJob(
        run_id=job.run_id,
        seed_paper=job.seed_paper,
        seed_papers=list(job.seed_papers),
        input_mode=input_mode or job.input_mode,
        reconstruction_mode=job.reconstruction_mode,
        source_run_id=job.source_run_id,
        user_prompt=job.user_prompt,
        seed_paper_id=job.seed_paper_id,
        seed_paper_title=job.seed_paper_title,
        seed_paper_titles=list(job.seed_paper_titles),
        seed_csv_id=job.seed_csv_id,
        seed_csv_filename=job.seed_csv_filename,
        selected_models=list(job.selected_models),
        per_model_budget_usd=job.per_model_budget_usd,
        model_spend=job.model_spend,
        evaluation_mode=evaluation_mode,
        cutoff_date=cutoff_date,
        hindsight_ground_truth_days=hindsight_ground_truth_days,
        status=job.status,
        progress_message=job.progress_message,
        events=events,
        results=[slim_pipeline_result_for_api(item) for item in refreshed_results],
        result=None,
        error=job.error,
        continuable=continuable,
        retryable_failed_seeds=list(retryable_failed_seeds or []),
        judge_position_bias=judge_position_bias,
        created_at=job.created_at,
        updated_at=job.updated_at,
        completed_at=job.completed_at,
    )
