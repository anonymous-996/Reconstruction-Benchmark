"""Tests for appending judges to reconstruction benchmarks."""

from unittest.mock import MagicMock

from ai_professor.evaluation.reconstruction_benchmark import aggregate_benchmark_summary
from ai_professor.models.schemas import (
    PlausibleIdea,
    ReconstructionBenchmarkCase,
    ReconstructionHypothesisVerdict,
    ReconstructionJudgeVerdict,
    ReconstructionResult,
    ResearchIdea,
)
from ai_professor.pipeline.benchmark_rejudge import append_judge_to_results


def _idea(title: str) -> PlausibleIdea:
    return PlausibleIdea(
        title=title,
        summary=title,
        problem_gap="gap",
        proposed_approach="approach",
        expected_contribution="contrib",
        plausibility="high",
    )


def _verdict(judge_model_id: str, *, matched: bool = True) -> ReconstructionJudgeVerdict:
    return ReconstructionJudgeVerdict(
        judge_slot="judge",
        judge_model_id=judge_model_id,
        verdict="match" if matched else "no_match",
        matched_hypothesis_id="hypothesis-1" if matched else None,
        hypothesis_verdicts=[
            ReconstructionHypothesisVerdict(
                hypothesis_id="hypothesis-1",
                matched=matched,
            )
        ],
    )


def test_append_judge_to_results_adds_verdict_and_per_judge_stats() -> None:
    reconstruction = ReconstructionResult(hypotheses=[_idea("A")], selected_proxy=_idea("A"))
    case = ReconstructionBenchmarkCase(
        proposer="gpt",
        proposer_model_id="openai/gpt",
        reconstruction=reconstruction,
        verdicts=[_verdict("judge/a")],
    )
    from ai_professor.models.schemas import PipelineResult

    result = PipelineResult(
        run_id="run-1",
        seed_query="Paper title",
        seed_paper_id="paper-1",
        seed_paper_title="Paper title",
        seed_paper_abstract="Paper abstract",
        sessions=[],
        candidate_pool=[],
        tournament_matches=[],
        benchmark_ground_truth=ResearchIdea(
            title="GT",
            summary="summary",
            problem_gap="gap",
            proposed_approach="approach",
            expected_contribution="contrib",
        ),
        benchmark_cases=[case],
        benchmark_summary=aggregate_benchmark_summary(
            [case],
            judge_model_ids=["judge/a"],
            total_papers=1,
        ),
    )

    llm = MagicMock()
    judged_verdict = _verdict("judge/b", matched=False)
    mock_judge = MagicMock()
    mock_judge.judge.return_value = judged_verdict

    from ai_professor.pipeline import benchmark_rejudge as module

    original = module.ReconstructionJudge
    module.ReconstructionJudge = MagicMock(return_value=mock_judge)
    try:
        updated, judged_count = append_judge_to_results(
            [result],
            judge_model_id="judge/b",
            llm=llm,
        )
    finally:
        module.ReconstructionJudge = original

    assert judged_count == 1
    assert mock_judge.judge.call_args.args[:2] == ("Paper title", "Paper abstract")
    assert len(updated[0].benchmark_cases[0].verdicts) == 2
    summary = updated[0].benchmark_summary
    assert summary is not None
    assert summary.judge_model_ids == ["judge/a", "judge/b"]
    assert len(summary.per_judge) == 2


def test_append_judge_to_results_skips_self_judge() -> None:
    reconstruction = ReconstructionResult(hypotheses=[_idea("A")], selected_proxy=_idea("A"))
    case = ReconstructionBenchmarkCase(
        proposer="gpt",
        proposer_model_id="openai/gpt",
        reconstruction=reconstruction,
        verdicts=[_verdict("judge/a")],
    )
    from ai_professor.models.schemas import PipelineResult

    result = PipelineResult(
        run_id="run-1",
        seed_query="Paper title",
        seed_paper_id="paper-1",
        seed_paper_title="Paper title",
        seed_paper_abstract="Paper abstract",
        sessions=[],
        candidate_pool=[],
        tournament_matches=[],
        benchmark_ground_truth=ResearchIdea(
            title="GT",
            summary="summary",
            problem_gap="gap",
            proposed_approach="approach",
            expected_contribution="contrib",
        ),
        benchmark_cases=[case],
        benchmark_summary=aggregate_benchmark_summary(
            [case],
            judge_model_ids=["judge/a"],
            total_papers=1,
        ),
    )

    llm = MagicMock()
    mock_judge = MagicMock()
    mock_judge.judge.return_value = _verdict("openai/gpt", matched=False)

    from ai_professor.pipeline import benchmark_rejudge as module

    original = module.ReconstructionJudge
    module.ReconstructionJudge = MagicMock(return_value=mock_judge)
    try:
        updated, judged_count = append_judge_to_results(
            [result],
            judge_model_id="openai/gpt",
            llm=llm,
        )
    finally:
        module.ReconstructionJudge = original

    assert judged_count == 0
    assert mock_judge.judge.call_count == 0
    assert len(updated[0].benchmark_cases[0].verdicts) == 1


def test_append_judge_to_results_filters_proposers_by_whitelist() -> None:
    reconstruction = ReconstructionResult(hypotheses=[_idea("A")], selected_proxy=_idea("A"))
    allowed_case = ReconstructionBenchmarkCase(
        proposer="allowed",
        proposer_model_id="model/allowed",
        reconstruction=reconstruction,
        verdicts=[_verdict("judge/a")],
    )
    excluded_case = allowed_case.model_copy(
        deep=True,
        update={
            "proposer": "excluded",
            "proposer_model_id": "model/excluded",
        },
    )
    from ai_professor.models.schemas import PipelineResult

    result = PipelineResult(
        run_id="run-1",
        seed_query="Paper title",
        seed_paper_id="paper-1",
        seed_paper_title="Paper title",
        seed_paper_abstract="Paper abstract",
        sessions=[],
        candidate_pool=[],
        tournament_matches=[],
        benchmark_ground_truth=ResearchIdea(
            title="GT",
            summary="summary",
            problem_gap="gap",
            proposed_approach="approach",
            expected_contribution="contrib",
        ),
        benchmark_cases=[allowed_case, excluded_case],
        benchmark_summary=aggregate_benchmark_summary(
            [allowed_case, excluded_case],
            judge_model_ids=["judge/a"],
            total_papers=1,
        ),
    )

    mock_judge = MagicMock()
    mock_judge.judge.return_value = _verdict("judge/b", matched=False)
    from ai_professor.pipeline import benchmark_rejudge as module

    original = module.ReconstructionJudge
    module.ReconstructionJudge = MagicMock(return_value=mock_judge)
    try:
        updated, judged_count = append_judge_to_results(
            [result],
            judge_model_id="judge/b",
            llm=MagicMock(),
            proposer_model_ids=["model/allowed"],
        )
    finally:
        module.ReconstructionJudge = original

    assert judged_count == 1
    assert mock_judge.judge.call_count == 1
    assert len(updated[0].benchmark_cases[0].verdicts) == 2
    assert len(updated[0].benchmark_cases[1].verdicts) == 1


def test_append_multiple_judges_to_results() -> None:
    reconstruction = ReconstructionResult(hypotheses=[_idea("A")], selected_proxy=_idea("A"))
    case = ReconstructionBenchmarkCase(
        proposer="gpt",
        proposer_model_id="openai/gpt",
        reconstruction=reconstruction,
        verdicts=[_verdict("judge/a")],
    )
    from ai_professor.models.schemas import PipelineResult

    result = PipelineResult(
        run_id="run-1",
        seed_query="Paper title",
        seed_paper_id="paper-1",
        seed_paper_title="Paper title",
        seed_paper_abstract="Paper abstract",
        sessions=[],
        candidate_pool=[],
        tournament_matches=[],
        benchmark_ground_truth=ResearchIdea(
            title="GT",
            summary="summary",
            problem_gap="gap",
            proposed_approach="approach",
            expected_contribution="contrib",
        ),
        benchmark_cases=[case],
        benchmark_summary=aggregate_benchmark_summary(
            [case],
            judge_model_ids=["judge/a"],
            total_papers=1,
        ),
    )

    llm = MagicMock()
    verdict_b = _verdict("judge/b", matched=False)
    verdict_c = _verdict("judge/c", matched=True)
    mock_judge = MagicMock()
    mock_judge.judge.side_effect = [verdict_b, verdict_c]

    from ai_professor.pipeline import benchmark_rejudge as module

    original = module.ReconstructionJudge
    module.ReconstructionJudge = MagicMock(return_value=mock_judge)
    try:
        current = [result]
        current, count_b = append_judge_to_results(
            current,
            judge_model_id="judge/b",
            llm=llm,
        )
        current, count_c = append_judge_to_results(
            current,
            judge_model_id="judge/c",
            llm=llm,
        )
    finally:
        module.ReconstructionJudge = original

    assert count_b == 1
    assert count_c == 1
    assert len(current[0].benchmark_cases[0].verdicts) == 3
    summary = current[0].benchmark_summary
    assert summary is not None
    assert summary.judge_model_ids == ["judge/a", "judge/b", "judge/c"]
    assert len(summary.per_judge) == 3


def test_append_judge_request_accepts_multiple_ids() -> None:
    from ai_professor.jobs.models import AppendJudgeRequest

    request = AppendJudgeRequest(
        judge_model_ids=[" openai/gpt ", "anthropic/claude", "openai/gpt"],
        model_whitelist=[" model/a ", "model/b", "model/a"],
    )
    assert request.judge_model_ids == ["openai/gpt", "anthropic/claude"]
    assert request.judge_model_id == "openai/gpt"
    assert request.model_whitelist == ["model/a", "model/b"]
