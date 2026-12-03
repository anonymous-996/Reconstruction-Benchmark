"""Aggregate reconstruction benchmark statistics."""

from __future__ import annotations

from collections import defaultdict

from ai_professor.agents.reconstruction_judge import compute_case_match_rate
from ai_professor.models.schemas import (
    PipelineResult,
    ReconstructionBenchmarkCase,
    ReconstructionBenchmarkSummary,
    ReconstructionJudgeStats,
    ReconstructionJudgeVerdict,
    ReconstructionModelStats,
)


def verdict_for_judge(
    case: ReconstructionBenchmarkCase,
    judge_model_id: str,
) -> ReconstructionJudgeVerdict | None:
    for verdict in case.verdicts:
        if verdict.judge_model_id == judge_model_id:
            return verdict
    return None


def can_judge_proposer(judge_model_id: str, proposer_model_id: str) -> bool:
    return judge_model_id != proposer_model_id


def eligible_judge_model_ids(
    judge_model_ids: list[str],
    proposer_model_id: str,
) -> list[str]:
    return [
        judge_model_id
        for judge_model_id in judge_model_ids
        if can_judge_proposer(judge_model_id, proposer_model_id)
    ]


def eligible_verdicts_for_case(
    case: ReconstructionBenchmarkCase,
    judge_model_ids: list[str] | None = None,
) -> list[ReconstructionJudgeVerdict]:
    if judge_model_ids:
        verdicts: list[ReconstructionJudgeVerdict] = []
        seen: set[str] = set()
        for judge_model_id in judge_model_ids:
            if not can_judge_proposer(judge_model_id, case.proposer_model_id):
                continue
            verdict = verdict_for_judge(case, judge_model_id)
            if verdict is None or verdict.judge_model_id in seen:
                continue
            verdicts.append(verdict)
            seen.add(verdict.judge_model_id)
        return verdicts
    return [
        verdict
        for verdict in case.verdicts
        if can_judge_proposer(verdict.judge_model_id, case.proposer_model_id)
    ]


def compute_case_average_match_rate(
    case: ReconstructionBenchmarkCase,
    judge_model_ids: list[str] | None = None,
) -> tuple[float, int]:
    verdicts = eligible_verdicts_for_case(case, judge_model_ids)
    if not verdicts:
        return 0.0, 0
    rates: list[float] = []
    counts: list[int] = []
    for verdict in verdicts:
        match_rate, match_count = compute_case_match_rate(case.reconstruction, verdict)
        rates.append(match_rate)
        counts.append(match_count)
    avg_rate = round(sum(rates) / len(rates), 4)
    avg_count = round(sum(counts) / len(counts))
    return avg_rate, avg_count


def apply_case_match_rates(
    cases: list[ReconstructionBenchmarkCase],
    *,
    judge_model_ids: list[str],
) -> None:
    for case in cases:
        match_rate, match_count = compute_case_average_match_rate(case, judge_model_ids)
        case.match_rate = match_rate
        case.match_count = match_count


def _mean_rate(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def _per_model_stats(
    grouped: dict[str, list[tuple[float, str]]],
) -> list[ReconstructionModelStats]:
    per_model: list[ReconstructionModelStats] = []
    for proposer, rows in sorted(grouped.items()):
        paper_count = len(rows)
        proposer_model_id = rows[0][1] if rows else ""
        per_model.append(
            ReconstructionModelStats(
                proposer=proposer,
                proposer_model_id=proposer_model_id,
                paper_count=paper_count,
                match_rate=_mean_rate([row[0] for row in rows]),
            )
        )
    return per_model


def build_per_judge_stats(
    cases: list[ReconstructionBenchmarkCase],
    judge_model_ids: list[str],
) -> list[ReconstructionJudgeStats]:
    per_judge: list[ReconstructionJudgeStats] = []
    for index, judge_model_id in enumerate(judge_model_ids):
        grouped: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for case in cases:
            if not can_judge_proposer(judge_model_id, case.proposer_model_id):
                continue
            verdict = verdict_for_judge(case, judge_model_id)
            if verdict is None:
                continue
            match_rate, _ = compute_case_match_rate(case.reconstruction, verdict)
            grouped[case.proposer].append((match_rate, case.proposer_model_id))
        per_judge.append(
            ReconstructionJudgeStats(
                judge_model_id=judge_model_id,
                judge_slot="judge" if index == 0 else f"judge-{index + 1}",
                per_model=_per_model_stats(grouped),
            )
        )
    return per_judge


def aggregate_benchmark_summary(
    cases: list[ReconstructionBenchmarkCase],
    *,
    judge_model_ids: list[str],
    total_papers: int,
) -> ReconstructionBenchmarkSummary:
    if not judge_model_ids:
        raise ValueError("At least one judge model id is required")

    apply_case_match_rates(cases, judge_model_ids=judge_model_ids)

    grouped: dict[str, list[ReconstructionBenchmarkCase]] = defaultdict(list)
    for case in cases:
        grouped[case.proposer].append(case)

    per_model: list[ReconstructionModelStats] = []
    for proposer, proposer_cases in sorted(grouped.items()):
        per_model.append(
            ReconstructionModelStats(
                proposer=proposer,
                proposer_model_id=proposer_cases[0].proposer_model_id,
                paper_count=len(proposer_cases),
                match_rate=_mean_rate([item.match_rate for item in proposer_cases]),
            )
        )

    return ReconstructionBenchmarkSummary(
        judge_model_ids=judge_model_ids,
        total_papers=total_papers,
        total_cases=len(cases),
        per_model=per_model,
        per_judge=build_per_judge_stats(cases, judge_model_ids),
    )


def _judge_model_ids_for_cases(
    cases: list[ReconstructionBenchmarkCase],
    *,
    judge_model_ids: list[str] | None = None,
) -> list[str]:
    if judge_model_ids:
        return list(judge_model_ids)
    seen: set[str] = set()
    ordered: list[str] = []
    for case in cases:
        for verdict in case.verdicts:
            judge_id = verdict.judge_model_id.strip()
            if not judge_id or judge_id in seen:
                continue
            seen.add(judge_id)
            ordered.append(judge_id)
    return ordered


def refresh_benchmark_match_scores(
    cases: list[ReconstructionBenchmarkCase],
    *,
    judge_model_ids: list[str] | None = None,
) -> None:
    if not cases:
        return
    resolved_judge_ids = _judge_model_ids_for_cases(cases, judge_model_ids=judge_model_ids)
    if not resolved_judge_ids:
        return
    apply_case_match_rates(cases, judge_model_ids=resolved_judge_ids)


def refresh_benchmark_results_scores(
    results: list[PipelineResult],
) -> list[PipelineResult]:
    if not results:
        return results

    all_cases: list[ReconstructionBenchmarkCase] = []
    for result in results:
        all_cases.extend(result.benchmark_cases or [])
    if not all_cases:
        return results

    judge_model_ids = _judge_model_ids_for_cases(
        all_cases,
        judge_model_ids=list(results[0].benchmark_summary.judge_model_ids)
        if results[0].benchmark_summary is not None
        else None,
    )
    if not judge_model_ids:
        return results

    summary = aggregate_benchmark_summary(
        all_cases,
        judge_model_ids=judge_model_ids,
        total_papers=len(results),
    )

    offset = 0
    refreshed: list[PipelineResult] = []
    for result in results:
        case_count = len(result.benchmark_cases or [])
        result.benchmark_cases = all_cases[offset : offset + case_count]
        offset += case_count
        result.benchmark_summary = summary
        refreshed.append(result)
    return refreshed


def refresh_pipeline_result_benchmark_scores(result: PipelineResult) -> PipelineResult:
    if not result.benchmark_cases:
        return result
    return refresh_benchmark_results_scores([result])[0]
