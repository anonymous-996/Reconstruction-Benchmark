"""Append additional judges to completed reconstruction benchmark runs."""

from __future__ import annotations

from typing import Callable

from ai_professor.agents.reconstruction_judge import ReconstructionJudge, compute_case_match_rate
from ai_professor.evaluation.reconstruction_benchmark import (
    aggregate_benchmark_summary,
    can_judge_proposer,
    compute_case_average_match_rate,
    verdict_for_judge,
)
from ai_professor.llm.openrouter import OpenRouterClient
from ai_professor.models.schemas import (
    PipelineResult,
    ReconstructionBenchmarkCase,
    ReconstructionJudgeVerdict,
)


def append_judge_to_results(
    results: list[PipelineResult],
    *,
    judge_model_id: str,
    llm: OpenRouterClient,
    judge_slot: str | None = None,
    proposer_model_ids: list[str] | None = None,
    audit: Callable[[str, dict], None] | None = None,
) -> tuple[list[PipelineResult], int]:
    audit = audit or (lambda _event, _payload: None)
    if not results:
        raise ValueError("No benchmark results to re-judge")

    existing_ids: list[str] = []
    if results[0].benchmark_summary is not None:
        existing_ids = list(results[0].benchmark_summary.judge_model_ids)
    if judge_model_id in existing_ids:
        raise ValueError(f"Judge model already applied: {judge_model_id}")

    resolved_slot = judge_slot or f"judge-{len(existing_ids) + 1}"
    judge = ReconstructionJudge(llm, judge_model_id, slot=resolved_slot)
    allowed_proposers = set(proposer_model_ids) if proposer_model_ids is not None else None
    judged_count = 0
    all_cases: list[ReconstructionBenchmarkCase] = []

    for result in results:
        seed_title = result.seed_paper_title
        seed_abstract = result.seed_paper_abstract
        if not seed_abstract and result.benchmark_ground_truth is not None:
            seed_abstract = result.benchmark_ground_truth.summary
        if not seed_title and result.benchmark_ground_truth is not None:
            seed_title = result.benchmark_ground_truth.title
        if not seed_title:
            continue
        for case in result.benchmark_cases:
            if (
                allowed_proposers is not None
                and case.proposer_model_id not in allowed_proposers
            ):
                all_cases.append(case)
                continue
            if verdict_for_judge(case, judge_model_id) is not None:
                all_cases.append(case)
                continue
            if not can_judge_proposer(judge_model_id, case.proposer_model_id):
                all_cases.append(case)
                continue
            verdict = judge.judge(seed_title, seed_abstract, case.reconstruction)
            case.verdicts.append(verdict)
            judged_count += 1
            all_cases.append(case)
            match_rate, match_count = compute_case_match_rate(
                case.reconstruction,
                verdict,
            )
            audit(
                "reconstruction_judged",
                {
                    "proposer": case.proposer,
                    "proposer_model_id": case.proposer_model_id,
                    "judge_slot": verdict.judge_slot,
                    "judge_model_id": verdict.judge_model_id,
                    "verdict": verdict.verdict,
                    "matched_hypothesis_id": verdict.matched_hypothesis_id,
                    "hypothesis_verdicts": [
                        item.model_dump(mode="json") for item in verdict.hypothesis_verdicts
                    ],
                    "match_rate": match_rate,
                    "match_count": match_count,
                    "hypothesis_count": len(case.reconstruction.hypotheses),
                    "reconstruction": case.reconstruction.model_dump(mode="json"),
                    "seed_paper_title": seed_title,
                    "seed_paper_abstract": seed_abstract,
                    "seed_paper_id": result.seed_paper_id,
                    "append_judge": True,
                },
            )

    judge_model_ids = [*existing_ids, judge_model_id]
    summary = aggregate_benchmark_summary(
        all_cases,
        judge_model_ids=judge_model_ids,
        total_papers=len(results),
    )
    for result in results:
        result.benchmark_summary = summary

    audit("benchmark_completed", summary.model_dump(mode="json"))
    return results, judged_count


def merge_verdict_into_case(
    case: ReconstructionBenchmarkCase,
    verdict: ReconstructionJudgeVerdict,
    *,
    judge_model_ids: list[str],
) -> None:
    existing = verdict_for_judge(case, verdict.judge_model_id)
    if existing is None:
        case.verdicts.append(verdict)
    match_rate, match_count = compute_case_average_match_rate(case, judge_model_ids)
    case.match_rate = match_rate
    case.match_count = match_count
