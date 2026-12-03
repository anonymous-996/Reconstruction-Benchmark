"""Tests for reconstruction benchmark aggregation and judging."""

import pytest

from ai_professor.agents.reconstruction_judge import compute_case_match_rate
from ai_professor.evaluation.reconstruction_benchmark import aggregate_benchmark_summary
from ai_professor.evaluation.reconstruction_benchmark import (
    refresh_benchmark_results_scores,
    refresh_pipeline_result_benchmark_scores,
)
from ai_professor.models.schemas import (
    PipelineResult,
    PlausibleIdea,
    ReconstructionBenchmarkCase,
    ReconstructionHypothesisVerdict,
    ReconstructionJudgeVerdict,
    ReconstructionResult,
)


def _idea(title: str) -> PlausibleIdea:
    return PlausibleIdea(
        title=title,
        summary=title,
        problem_gap="gap",
        proposed_approach="approach",
        expected_contribution="contrib",
        plausibility="high",
    )


def test_compute_case_match_rate() -> None:
    reconstruction = ReconstructionResult(
        hypotheses=[_idea("A"), _idea("B"), _idea("C")],
        selected_proxy=_idea("B"),
    )
    verdict = ReconstructionJudgeVerdict(
        judge_slot="judge",
        judge_model_id="judge-model",
        verdict="match",
        matched_hypothesis_id="hypothesis-2",
        hypothesis_verdicts=[
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-1", matched=False),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-2", matched=True),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-3", matched=False),
        ],
    )
    match_rate, match_count = compute_case_match_rate(reconstruction, verdict)
    assert match_rate == pytest.approx(0.3333, rel=1e-3)
    assert match_count == 1


def test_compute_case_match_rate_with_two_matches() -> None:
    reconstruction = ReconstructionResult(
        hypotheses=[_idea("A"), _idea("B"), _idea("C"), _idea("D"), _idea("E")],
        selected_proxy=_idea("E"),
    )
    verdict = ReconstructionJudgeVerdict(
        judge_slot="judge",
        judge_model_id="judge-model",
        verdict="match",
        matched_hypothesis_id="hypothesis-1",
        hypothesis_verdicts=[
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-1", matched=True),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-2", matched=True),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-3", matched=False),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-4", matched=False),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-5", matched=False),
        ],
    )
    match_rate, match_count = compute_case_match_rate(reconstruction, verdict)
    assert match_rate == pytest.approx(0.4)
    assert match_count == 2


def test_aggregate_benchmark_summary_per_model() -> None:
    verdict_match = ReconstructionJudgeVerdict(
        judge_slot="judge",
        judge_model_id="anthropic/claude",
        verdict="match",
        matched_hypothesis_id="hypothesis-1",
        hypothesis_verdicts=[
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-1", matched=True),
        ],
    )
    verdict_no_match = ReconstructionJudgeVerdict(
        judge_slot="judge",
        judge_model_id="anthropic/claude",
        verdict="no_match",
        matched_hypothesis_id=None,
        hypothesis_verdicts=[
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-1", matched=False),
        ],
    )
    cases = [
        ReconstructionBenchmarkCase(
            proposer="gpt",
            proposer_model_id="openai/gpt",
            reconstruction=ReconstructionResult(hypotheses=[_idea("A")], selected_proxy=_idea("A")),
            verdicts=[verdict_match],
        ),
        ReconstructionBenchmarkCase(
            proposer="gpt",
            proposer_model_id="openai/gpt",
            reconstruction=ReconstructionResult(hypotheses=[_idea("B")], selected_proxy=_idea("B")),
            verdicts=[verdict_no_match],
        ),
        ReconstructionBenchmarkCase(
            proposer="claude",
            proposer_model_id="anthropic/claude",
            reconstruction=ReconstructionResult(hypotheses=[_idea("C")], selected_proxy=_idea("C")),
            verdicts=[verdict_no_match],
        ),
    ]
    summary = aggregate_benchmark_summary(
        cases,
        judge_model_ids=["anthropic/claude"],
        total_papers=2,
    )
    assert summary.total_cases == 3
    gpt = next(item for item in summary.per_model if item.proposer == "gpt")
    claude = next(item for item in summary.per_model if item.proposer == "claude")
    assert gpt.match_rate == 0.5
    assert claude.match_rate == 0.0


def test_compute_case_average_match_rate_across_judges() -> None:
    verdict_match = ReconstructionJudgeVerdict(
        judge_slot="judge",
        judge_model_id="judge/a",
        verdict="match",
        matched_hypothesis_id="hypothesis-1",
        hypothesis_verdicts=[
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-1", matched=True),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-2", matched=False),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-3", matched=False),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-4", matched=False),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-5", matched=False),
        ],
    )
    verdict_no_match = ReconstructionJudgeVerdict(
        judge_slot="judge-2",
        judge_model_id="judge/b",
        verdict="no_match",
        matched_hypothesis_id=None,
        hypothesis_verdicts=[
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-1", matched=False),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-2", matched=False),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-3", matched=False),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-4", matched=False),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-5", matched=False),
        ],
    )
    case = ReconstructionBenchmarkCase(
        proposer="gpt",
        proposer_model_id="openai/gpt",
        reconstruction=ReconstructionResult(
            hypotheses=[_idea("A"), _idea("B"), _idea("C"), _idea("D"), _idea("E")],
            selected_proxy=_idea("A"),
        ),
        verdicts=[verdict_match, verdict_no_match],
    )
    summary = aggregate_benchmark_summary(
        [case],
        judge_model_ids=["judge/a", "judge/b"],
        total_papers=1,
    )
    assert case.match_rate == pytest.approx(0.1)
    assert case.match_count == 0
    gpt = next(item for item in summary.per_model if item.proposer == "gpt")
    assert gpt.match_rate == pytest.approx(0.1)


def test_aggregate_benchmark_summary_skips_self_judge_for_average() -> None:
    verdict_match = ReconstructionJudgeVerdict(
        judge_slot="judge-2",
        judge_model_id="judge/b",
        verdict="match",
        matched_hypothesis_id="hypothesis-1",
        hypothesis_verdicts=[
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-1", matched=True),
        ],
    )
    case = ReconstructionBenchmarkCase(
        proposer="gpt",
        proposer_model_id="openai/gpt",
        reconstruction=ReconstructionResult(hypotheses=[_idea("A")], selected_proxy=_idea("A")),
        verdicts=[verdict_match],
    )
    summary = aggregate_benchmark_summary(
        [case],
        judge_model_ids=["openai/gpt", "judge/b"],
        total_papers=1,
    )
    assert case.match_rate == 1.0
    assert case.match_count == 1
    gpt = next(item for item in summary.per_model if item.proposer == "gpt")
    assert gpt.match_rate == 1.0


def test_refresh_pipeline_result_benchmark_scores_recomputes_stale_zeros() -> None:
    verdict_match = ReconstructionJudgeVerdict(
        judge_slot="judge",
        judge_model_id="judge/a",
        verdict="match",
        matched_hypothesis_id="hypothesis-1",
        hypothesis_verdicts=[
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-1", matched=True),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-2", matched=False),
            ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-3", matched=False),
        ],
    )
    case = ReconstructionBenchmarkCase(
        proposer="gpt",
        proposer_model_id="openai/gpt",
        reconstruction=ReconstructionResult(
            hypotheses=[_idea("A"), _idea("B"), _idea("C")],
            selected_proxy=_idea("A"),
        ),
        verdicts=[verdict_match],
        match_rate=0.0,
        match_count=0,
    )
    result = refresh_pipeline_result_benchmark_scores(
        PipelineResult(
            run_id="run-1",
            seed_paper_id="paper-1",
            seed_query="paper",
            sessions=[],
            candidate_pool=[],
            tournament_matches=[],
            benchmark_cases=[case],
            benchmark_summary=aggregate_benchmark_summary(
                [case],
                judge_model_ids=["judge/a"],
                total_papers=1,
            ),
        )
    )
    assert result.benchmark_cases[0].match_rate == pytest.approx(0.3333, rel=1e-3)
    assert result.benchmark_cases[0].match_count == 1
    assert result.benchmark_summary is not None
    assert result.benchmark_summary.per_model[0].match_rate == pytest.approx(0.3333, rel=1e-3)


def test_refresh_benchmark_results_scores_aggregates_multi_paper() -> None:
    verdicts_by_paper = [
        ReconstructionJudgeVerdict(
            judge_slot="judge",
            judge_model_id="judge/a",
            verdict="match",
            matched_hypothesis_id="hypothesis-1",
            hypothesis_verdicts=[
                ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-1", matched=True),
            ],
        ),
        ReconstructionJudgeVerdict(
            judge_slot="judge",
            judge_model_id="judge/a",
            verdict="no_match",
            matched_hypothesis_id=None,
            hypothesis_verdicts=[
                ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-1", matched=False),
            ],
        ),
        ReconstructionJudgeVerdict(
            judge_slot="judge",
            judge_model_id="judge/a",
            verdict="match",
            matched_hypothesis_id="hypothesis-1",
            hypothesis_verdicts=[
                ReconstructionHypothesisVerdict(hypothesis_id="hypothesis-1", matched=True),
            ],
        ),
    ]
    results = [
        PipelineResult(
            run_id="run-1",
            seed_paper_id=f"paper-{index}",
            seed_query=f"paper-{index}",
            sessions=[],
            candidate_pool=[],
            tournament_matches=[],
            benchmark_cases=[
                ReconstructionBenchmarkCase(
                    proposer="gpt",
                    proposer_model_id="openai/gpt",
                    reconstruction=ReconstructionResult(
                        hypotheses=[_idea("A")],
                        selected_proxy=_idea("A"),
                    ),
                    verdicts=[verdict],
                ),
            ],
        )
        for index, verdict in enumerate(verdicts_by_paper, start=1)
    ]
    refreshed = refresh_benchmark_results_scores(results)
    summary = refreshed[0].benchmark_summary
    assert summary is not None
    assert summary.total_papers == 3
    assert summary.total_cases == 3
    gpt = next(item for item in summary.per_model if item.proposer == "gpt")
    assert gpt.paper_count == 3
    assert gpt.match_rate == pytest.approx(2 / 3, rel=1e-3)
    assert all(item.benchmark_summary == summary for item in refreshed)
