"""Reference pipeline Step A orchestration."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from ai_professor.agents.ground_truth_extractor import GroundTruthExtractor
from ai_professor.agents.idea_reconstructor import IdeaReconstructor
from ai_professor.agents.reconstruction_judge import (
    JudgeModelSkipped,
    ReconstructionJudge,
    compute_case_match_rate,
    format_ground_truth_for_audit,
)
from ai_professor.evaluation.reconstruction_benchmark import compute_case_average_match_rate
from ai_professor.evaluation.reconstruction import select_proxy_hypothesis
from ai_professor.llm.openrouter import OpenRouterClient, OpenRouterError
from ai_professor.models.schemas import (
    ReconstructionBenchmarkCase,
    ReconstructionHypothesisVerdict,
    ReconstructionJudgeVerdict,
    ReconstructionResult,
    ReferenceContext,
    ResearchIdea,
)
from ai_professor.models.enums import ReconstructionMode
from ai_professor.models.participants import normalize_model_id

logger = logging.getLogger(__name__)


def run_step_a(
    context: ReferenceContext,
    *,
    llm: OpenRouterClient,
    model_id: str,
    proposer_slot: str,
    audit: Callable[[str, dict], None] | None = None,
) -> ReconstructionResult:
    audit = audit or (lambda _event, _payload: None)
    reconstructor = IdeaReconstructor(llm, model_id, slot=proposer_slot)
    try:
        reconstruction = reconstructor.generate_hypotheses(context)
    except (OpenRouterError, ValueError) as exc:
        # Empty/refused proposer output (OpenRouterError or "no hypotheses") must
        # not crash the benchmark. Degrade to an empty reconstruction so judging
        # records a no-match for this proposer without issuing judge LLM calls.
        logger.warning(
            "Proposer %s (%s) returned no usable content; treating as no-match: %s",
            proposer_slot,
            model_id,
            exc,
        )
        reconstruction = ReconstructionResult(
            selection_rationale=(
                f"Proposer unavailable ({model_id}); no hypotheses generated."
            ),
        )
        audit(
            "hypotheses_generated",
            {
                "proposer": proposer_slot,
                "hypothesis_count": 0,
                "hypotheses": [],
                "selected_proxy": None,
                "selection_rationale": reconstruction.selection_rationale,
                "proposer_unavailable": True,
                "error": str(exc),
            },
        )
        return reconstruction
    reconstruction = reconstruction.model_copy(
        update={"selected_proxy": select_proxy_hypothesis(reconstruction)},
    )
    audit(
        "hypotheses_generated",
        {
            "proposer": proposer_slot,
            "hypothesis_count": len(reconstruction.hypotheses),
            "hypotheses": [item.model_dump() for item in reconstruction.hypotheses],
            "selected_proxy": reconstruction.selected_proxy.model_dump()
            if reconstruction.selected_proxy
            else None,
            "selection_rationale": reconstruction.selection_rationale,
        },
    )
    return reconstruction


def extract_ground_truth(
    context: ReferenceContext,
    *,
    llm: OpenRouterClient,
    model_id: str | None = None,
    model_ids: list[str] | None = None,
    audit: Callable[[str, dict], None] | None = None,
) -> ResearchIdea:
    """Extract ground truth, skipping judge models that refuse (e.g. content_filter).

    ``model_ids`` should be the configured judge list; failing models are skipped
    in order. No extra models are introduced beyond that list.
    """
    audit = audit or (lambda _event, _payload: None)
    if context.target_paper is None:
        raise ValueError("Ground-truth extraction requires a resolved target paper")
    candidates: list[str] = []
    for mid in list(model_ids or []) + ([model_id] if model_id else []):
        if mid and mid not in candidates:
            candidates.append(mid)
    if not candidates:
        raise ValueError("Ground-truth extraction requires at least one model id")

    last_error: OpenRouterError | None = None
    for mid in candidates:
        extractor = GroundTruthExtractor(llm, mid)
        try:
            ground_truth = extractor.extract(context.target_paper)
        except OpenRouterError as exc:
            last_error = exc
            logger.warning(
                "Ground-truth model %s skipped after OpenRouter error: %s",
                mid,
                exc,
            )
            audit(
                "ground_truth_model_skipped",
                {
                    "seed_paper_id": context.target_paper.paper_id,
                    "seed_paper_title": context.target_paper.title,
                    "model_id": mid,
                    "error": str(exc),
                },
            )
            continue
        audit(
            "ground_truth_extracted",
            {
                "seed_paper_id": context.target_paper.paper_id,
                "seed_paper_title": context.target_paper.title,
                "model_id": mid,
                "ground_truth": format_ground_truth_for_audit(ground_truth),
            },
        )
        return ground_truth

    detail = str(last_error) if last_error is not None else "unknown error"
    raise OpenRouterError(
        "All configured ground-truth models were skipped "
        f"({len(candidates)} tried). Last error: {detail}"
    )


def judge_reconstruction_case(
    seed_title: str,
    seed_abstract: str,
    reconstruction: ReconstructionResult,
    *,
    llm: OpenRouterClient,
    judge_model_id: str,
    proposer_slot: str,
    proposer_model_id: str,
    judge_slot: str = "judge",
    audit: Callable[[str, dict], None] | None = None,
) -> ReconstructionBenchmarkCase:
    return judge_reconstruction_with_judges(
        seed_title,
        seed_abstract,
        reconstruction,
        llm=llm,
        judge_model_ids=[judge_model_id],
        proposer_slot=proposer_slot,
        proposer_model_id=proposer_model_id,
        judge_slots=[judge_slot],
        audit=audit,
    )


def apply_hypothesis_origin_recusal(
    verdict: ReconstructionJudgeVerdict,
    *,
    hypothesis_origin_model_ids: list[str],
    judge_model_id: str,
) -> ReconstructionJudgeVerdict:
    """Force unmatched for hypotheses originally produced by this judge model."""
    if not hypothesis_origin_model_ids:
        return verdict
    judge_norm = normalize_model_id(judge_model_id)
    updated: list[ReconstructionHypothesisVerdict] = []
    changed = False
    for index, item in enumerate(verdict.hypothesis_verdicts):
        origin = ""
        if index < len(hypothesis_origin_model_ids):
            origin = normalize_model_id(hypothesis_origin_model_ids[index])
        if origin and origin == judge_norm and item.matched:
            updated.append(
                item.model_copy(
                    update={
                        "matched": False,
                        "rationale": (
                            (item.rationale + " " if item.rationale else "")
                            + "[recused: judge authored this hypothesis]"
                        ).strip(),
                    }
                )
            )
            changed = True
        else:
            updated.append(item)
    if not changed:
        return verdict
    matched_ids = [item.hypothesis_id for item in updated if item.matched]
    return verdict.model_copy(
        update={
            "hypothesis_verdicts": updated,
            "matched_hypothesis_id": matched_ids[0] if matched_ids else None,
            "verdict": "match" if matched_ids else "no_match",
        }
    )


def judge_reconstruction_with_judges(
    seed_title: str,
    seed_abstract: str,
    reconstruction: ReconstructionResult,
    *,
    llm: OpenRouterClient,
    judge_model_ids: list[str],
    proposer_slot: str,
    proposer_model_id: str,
    judge_slots: list[str] | None = None,
    judge_concurrency: int = 1,
    audit: Callable[[str, dict], None] | None = None,
    hypothesis_origin_model_ids: list[str] | None = None,
    reconstruction_mode: ReconstructionMode = ReconstructionMode.DEFAULT,
) -> ReconstructionBenchmarkCase:
    audit = audit or (lambda _event, _payload: None)
    if not judge_model_ids:
        raise ValueError("At least one judge model is required")
    origin_ids = list(hypothesis_origin_model_ids or [])
    if not origin_ids:
        origin_ids = [
            hyp.origin_proposer_model_id or ""
            for hyp in reconstruction.hypotheses
        ]

    eligible_judges: list[tuple[str, str]] = []
    for index, judge_model_id in enumerate(judge_model_ids):
        # Case-level COI for Default mode (single proposer owns all hyps).
        # Multi-agent keeps all configured judges and applies per-hypothesis recusal.
        if (
            reconstruction_mode == ReconstructionMode.DEFAULT
            and judge_model_id == proposer_model_id
        ):
            continue
        judge_slot = (
            judge_slots[index]
            if judge_slots is not None and index < len(judge_slots)
            else ("judge" if index == 0 else f"judge-{index + 1}")
        )
        eligible_judges.append((judge_model_id, judge_slot))

    def _judge_one(item: tuple[str, str]) -> ReconstructionJudgeVerdict | None:
        judge_model_id, judge_slot = item
        judge = ReconstructionJudge(llm, judge_model_id, slot=judge_slot)
        try:
            # Multi-agent: recuse origin hyps before API calls to avoid wasted
            # judgments; keep post-hoc recusal as a safety net.
            verdict = judge.judge(
                seed_title,
                seed_abstract,
                reconstruction,
                hypothesis_origin_model_ids=origin_ids,
                recuse_origin_without_api=(
                    reconstruction_mode == ReconstructionMode.MULTI_AGENT
                ),
            )
        except JudgeModelSkipped as exc:
            logger.warning(
                "Skipping judge %s (%s): %s",
                judge_model_id,
                judge_slot,
                exc,
            )
            return None
        if reconstruction_mode == ReconstructionMode.MULTI_AGENT:
            verdict = apply_hypothesis_origin_recusal(
                verdict,
                hypothesis_origin_model_ids=origin_ids,
                judge_model_id=judge_model_id,
            )
        return verdict

    workers = min(max(1, judge_concurrency), len(eligible_judges)) if eligible_judges else 1
    if not eligible_judges:
        raw_verdicts: list[ReconstructionJudgeVerdict | None] = []
    elif workers <= 1:
        raw_verdicts = [_judge_one(item) for item in eligible_judges]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            # executor.map preserves configured judge order. Audit events remain
            # on this thread so audit.jsonl and progress consumers see the same
            # deterministic ordering as the original sequential implementation.
            raw_verdicts = list(executor.map(_judge_one, eligible_judges))

    verdicts: list[ReconstructionJudgeVerdict] = []
    for (judge_model_id, judge_slot), verdict in zip(
        eligible_judges,
        raw_verdicts,
        strict=True,
    ):
        if verdict is None:
            audit(
                "reconstruction_judge_skipped",
                {
                    "proposer": proposer_slot,
                    "proposer_model_id": proposer_model_id,
                    "judge_slot": judge_slot,
                    "judge_model_id": judge_model_id,
                    "seed_paper_title": seed_title,
                    "reconstruction_mode": reconstruction_mode.value,
                    "reason": "judge_model_unavailable",
                },
            )
            continue
        match_rate, match_count = compute_case_match_rate(
            reconstruction,
            verdict,
        )
        audit(
            "reconstruction_judged",
            {
                "proposer": proposer_slot,
                "proposer_model_id": proposer_model_id,
                "judge_slot": judge_slot,
                "judge_model_id": judge_model_id,
                "verdict": verdict.verdict,
                "matched_hypothesis_id": verdict.matched_hypothesis_id,
                "hypothesis_verdicts": [
                    item.model_dump(mode="json") for item in verdict.hypothesis_verdicts
                ],
                "match_rate": match_rate,
                "match_count": match_count,
                "hypothesis_count": len(reconstruction.hypotheses),
                "reconstruction": reconstruction.model_dump(mode="json"),
                "seed_paper_title": seed_title,
                "seed_paper_abstract": seed_abstract,
                "reconstruction_mode": reconstruction_mode.value,
                "hypothesis_origin_model_ids": origin_ids,
            },
        )
        verdicts.append(verdict)

    case = ReconstructionBenchmarkCase(
        proposer=proposer_slot,
        proposer_model_id=proposer_model_id,
        reconstruction=reconstruction,
        verdicts=verdicts,
        reconstruction_mode=reconstruction_mode,
        hypothesis_origin_model_ids=origin_ids,
    )
    match_rate, match_count = compute_case_average_match_rate(case, judge_model_ids)
    case.match_rate = match_rate
    case.match_count = match_count
    return case
