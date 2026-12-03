"""Append additional idea (proposer) models to completed reconstruction benchmarks."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

from ai_professor.config import Settings, get_settings
from ai_professor.evaluation.reconstruction_benchmark import aggregate_benchmark_summary
from ai_professor.llm.openrouter import OpenRouterClient
from ai_professor.models.participants import normalize_model_id, slug_from_model_id
from ai_professor.models.schemas import (
    PaperRecord,
    PipelineResult,
    ReferenceContext,
    ReferenceEntry,
)
from ai_professor.pipeline.reference_pipeline import (
    judge_reconstruction_with_judges,
    run_step_a,
)
from ai_professor.search.paper_identity import seed_ref_identity_key
from ai_professor.search.references import MIN_REFERENCE_COUNT, build_reference_context

logger = logging.getLogger(__name__)


def allocate_proposer_slot(model_id: str, existing_slots: set[str]) -> str:
    base = slug_from_model_id(model_id)
    key = base
    suffix = 2
    while key in existing_slots:
        key = f"{base}-{suffix}"
        suffix += 1
    return key


def existing_proposer_model_ids(results: list[PipelineResult]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for result in results:
        for case in result.benchmark_cases:
            model_id = normalize_model_id(case.proposer_model_id)
            if model_id and model_id not in seen:
                seen.add(model_id)
                ordered.append(model_id)
        for model_id in (result.participants or {}).values():
            normalized = normalize_model_id(model_id)
            if normalized and normalized not in seen:
                seen.add(normalized)
                ordered.append(normalized)
    return ordered


def _result_needs_proposer(result: PipelineResult) -> bool:
    seed_ref = (result.seed_query or result.seed_paper_id or result.seed_paper_title or "").strip()
    return bool(seed_ref or result.reference_context is not None)


def result_has_proposer(result: PipelineResult, proposer_model_id: str) -> bool:
    normalized = normalize_model_id(proposer_model_id)
    if not normalized:
        return False
    return any(
        normalize_model_id(case.proposer_model_id) == normalized
        for case in result.benchmark_cases
    )


def proposer_coverage(results: list[PipelineResult], proposer_model_id: str) -> tuple[int, int]:
    """Return (papers_with_proposer, papers_that_need_proposer)."""
    needed = [result for result in results if _result_needs_proposer(result)]
    have = sum(1 for result in needed if result_has_proposer(result, proposer_model_id))
    return have, len(needed)


def proposer_fully_applied(results: list[PipelineResult], proposer_model_id: str) -> bool:
    have, needed = proposer_coverage(results, proposer_model_id)
    return needed > 0 and have >= needed


def _result_identity_keys(result: PipelineResult) -> set[str]:
    keys: set[str] = set()
    for value in (
        result.seed_paper_id,
        result.seed_paper_title,
        result.seed_query,
    ):
        key = seed_ref_identity_key(value or "")
        if key:
            keys.add(key)
    return keys


def reference_context_from_audit_payload(
    payload: dict[str, Any],
    *,
    seed_paper_id: str = "",
    seed_paper_title: str = "",
    seed_paper_abstract: str = "",
) -> ReferenceContext | None:
    """Rebuild a Step A reference context from a stored references_resolved audit event."""
    visible = payload.get("visible_references") or []
    references: list[ReferenceEntry] = []
    for index, item in enumerate(visible, start=1):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        paper_id = str(item.get("paper_id") or "").strip()
        if not title and not paper_id:
            continue
        anonymous_id = str(item.get("anonymous_id") or "").strip() or f"ref-{index:03d}"
        references.append(
            ReferenceEntry(
                raw=title or paper_id,
                anonymous_id=anonymous_id,
                resolved=PaperRecord(
                    paper_id=paper_id or f"ref-{index:03d}",
                    title=title or paper_id,
                    abstract=str(item.get("abstract") or ""),
                    published=item.get("published"),
                    url=item.get("url"),
                    source="audit",
                ),
            )
        )
    if len(references) < MIN_REFERENCE_COUNT:
        return None

    target_id = str(payload.get("seed_paper_id") or seed_paper_id or "").strip() or "seed"
    target_title = (
        str(payload.get("seed_paper_title") or seed_paper_title or "").strip() or target_id
    )
    return ReferenceContext(
        target_paper=PaperRecord(
            paper_id=target_id,
            title=target_title,
            abstract=seed_paper_abstract or "",
            source="seed",
        ),
        references=references,
        step_a_cutoff=str(payload.get("step_a_cutoff") or "") or None,
    )


def load_reference_contexts_from_audit(audit_path: Path) -> dict[str, ReferenceContext]:
    """Map seed identity keys → reference contexts from audit.jsonl."""
    if not audit_path.exists():
        return {}
    contexts: dict[str, ReferenceContext] = {}
    with audit_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("event_type") != "references_resolved":
                continue
            payload = event.get("payload") or {}
            if not isinstance(payload, dict):
                continue
            context = reference_context_from_audit_payload(payload)
            if context is None:
                continue
            for value in (
                payload.get("seed_paper_id"),
                payload.get("seed_paper_title"),
                payload.get("seed_paper_ref"),
            ):
                key = seed_ref_identity_key(str(value or ""))
                if key:
                    contexts[key] = context
    return contexts


def hydrate_results_with_audit_references(
    results: list[PipelineResult],
    audit_path: Path,
) -> list[PipelineResult]:
    """Attach stored reference contexts from audit when PipelineResult lacks them."""
    missing = [item for item in results if item.reference_context is None]
    if not missing:
        return results
    contexts = load_reference_contexts_from_audit(audit_path)
    if not contexts:
        return results
    for result in missing:
        for key in _result_identity_keys(result):
            context = contexts.get(key)
            if context is None:
                continue
            # Prefer the run's seed abstract over the thin audit target stub.
            if result.seed_paper_abstract and context.target_paper is not None:
                context = context.model_copy(
                    update={
                        "target_paper": context.target_paper.model_copy(
                            update={"abstract": result.seed_paper_abstract}
                        )
                    }
                )
            result.reference_context = context
            break
    return results


def resolve_reference_context_for_result(
    result: PipelineResult,
    *,
    settings: Settings,
) -> ReferenceContext:
    """Reuse the original run's references; only re-fetch when nothing was stored."""
    if result.reference_context is not None and result.reference_context.references:
        return result.reference_context
    seed_ref = (result.seed_query or result.seed_paper_id or result.seed_paper_title or "").strip()
    if not seed_ref:
        raise ValueError("Result has no seed reference and no stored reference context")
    return build_reference_context(
        seed_paper_ref=seed_ref,
        settings=settings,
        literature_cutoff=None,
    )


def append_proposer_to_results(
    results: list[PipelineResult],
    *,
    proposer_model_id: str,
    llm: OpenRouterClient,
    judge_model_ids: list[str],
    summary_judge_model_ids: list[str] | None = None,
    settings: Settings | None = None,
    proposer_slot: str | None = None,
    audit: Callable[[str, dict], None] | None = None,
) -> tuple[list[PipelineResult], int]:
    """Run Step A + judges for one new idea model across all completed papers."""
    audit = audit or (lambda _event, _payload: None)
    settings = settings or get_settings()
    if not results:
        raise ValueError("No benchmark results to extend with a new idea model")
    if not judge_model_ids:
        raise ValueError("At least one judge model is required")

    normalized_proposer = normalize_model_id(proposer_model_id)
    if not normalized_proposer:
        raise ValueError("Idea model id cannot be empty")
    if proposer_fully_applied(results, normalized_proposer):
        raise ValueError(f"Idea model already applied: {normalized_proposer}")

    existing_slots: set[str] = set()
    existing_slot_for_model: str | None = None
    for result in results:
        existing_slots.update((result.participants or {}).keys())
        for case in result.benchmark_cases:
            if case.proposer:
                existing_slots.add(case.proposer)
            if (
                existing_slot_for_model is None
                and normalize_model_id(case.proposer_model_id) == normalized_proposer
                and case.proposer
            ):
                existing_slot_for_model = case.proposer
    resolved_slot = (
        proposer_slot
        or existing_slot_for_model
        or allocate_proposer_slot(normalized_proposer, existing_slots)
    )

    generated_count = 0
    failed_count = 0
    all_cases = []
    for result in results:
        seed_ref = (result.seed_query or result.seed_paper_id or result.seed_paper_title or "").strip()
        if not seed_ref and result.reference_context is None:
            all_cases.extend(result.benchmark_cases)
            continue
        if result_has_proposer(result, normalized_proposer):
            all_cases.extend(result.benchmark_cases)
            continue

        try:
            reference_context = resolve_reference_context_for_result(result, settings=settings)
            # Keep the reused context on the result so later appends / persistence stay local.
            result.reference_context = reference_context
            target_paper = reference_context.target_paper
            seed_title = (
                (target_paper.title if target_paper is not None else None)
                or result.seed_paper_title
                or seed_ref
            )
            seed_abstract = (
                (target_paper.abstract if target_paper is not None else None)
                or result.seed_paper_abstract
                or ""
            )
            if not seed_abstract and result.benchmark_ground_truth is not None:
                seed_abstract = result.benchmark_ground_truth.summary

            reconstruction = run_step_a(
                reference_context,
                llm=llm,
                model_id=normalized_proposer,
                proposer_slot=resolved_slot,
                audit=audit,
            )
            case = judge_reconstruction_with_judges(
                seed_title,
                seed_abstract,
                reconstruction,
                llm=llm,
                judge_model_ids=judge_model_ids,
                proposer_slot=resolved_slot,
                proposer_model_id=normalized_proposer,
                audit=lambda event, payload: audit(
                    event,
                    {**payload, "append_idea_model": True},
                ),
            )
            result.benchmark_cases.append(case)
            participants = dict(result.participants or {})
            participants[resolved_slot] = normalized_proposer
            result.participants = participants
            generated_count += 1
        except Exception as exc:
            failed_count += 1
            logger.exception(
                "Failed appending idea model %s for seed %s",
                normalized_proposer,
                seed_ref or result.seed_paper_title or result.seed_paper_id,
            )
            audit(
                "append_idea_paper_failed",
                {
                    "error": str(exc),
                    "proposer_model_id": normalized_proposer,
                    "proposer_slot": resolved_slot,
                    "seed_paper_ref": seed_ref,
                    "seed_paper_title": result.seed_paper_title,
                    "seed_paper_id": result.seed_paper_id,
                },
            )
        all_cases.extend(result.benchmark_cases)

    summary = aggregate_benchmark_summary(
        all_cases,
        judge_model_ids=summary_judge_model_ids or judge_model_ids,
        total_papers=len(results),
    )
    for result in results:
        result.benchmark_summary = summary

    audit(
        "benchmark_completed",
        {
            **summary.model_dump(mode="json"),
            "append_idea_model": True,
            "appended_proposer_model_id": normalized_proposer,
            "appended_proposer_slot": resolved_slot,
            "generated_count": generated_count,
            "failed_count": failed_count,
        },
    )
    if generated_count == 0 and failed_count:
        raise RuntimeError(
            f"Idea model {normalized_proposer} failed on all {failed_count} remaining paper(s)"
        )
    return results, generated_count
