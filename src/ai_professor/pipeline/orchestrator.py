"""Top-level pipeline orchestration."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from ai_professor.config import Settings
from ai_professor.evaluation.embedding import get_specter2_encoder
from ai_professor.evaluation.hindsight import evaluate_idea_against_future_papers
from ai_professor.evaluation.reconstruction_benchmark import aggregate_benchmark_summary
from ai_professor.jobs.exceptions import RunCancelledError
from ai_professor.llm.openrouter import OpenRouterClient, OpenRouterError
from ai_professor.llm.cost_tracker import CostTracker
from ai_professor.jobs.run_layout import category_for_run, run_dir as layout_run_dir, artifacts_dir as layout_artifacts_dir
from ai_professor.logging.audit import AuditLogger
from ai_professor.models.enums import (
    EvaluationMode,
    HindSightSimilarityBackend,
    InputMode,
    ReconstructionMode,
    is_reconstruction_mode,
    normalize_input_mode,
    normalize_reconstruction_mode,
)
from ai_professor.models.schemas import (
    IdeaSessionResult,
    PipelineResult,
    ReconstructionBenchmarkCase,
    ReconstructionBenchmarkSummary,
    XThread,
)
from ai_professor.pipeline.checkpoint import (
    RunCheckpoint,
    deferred_failed_seeds_for_retry,
    delete_checkpoint,
    save_benchmark_checkpoint,
    save_checkpoint,
)
from ai_professor.pipeline.idea_cycle import IdeaCycleRunner
from ai_professor.pipeline.multi_agent_reconstruction import run_multi_agent_reconstruction_case
from ai_professor.pipeline.derive_multi_agent import FrozenRefsBundle, load_frozen_refs_bundle
from ai_professor.pipeline.reference_pipeline import (
    extract_ground_truth,
    judge_reconstruction_with_judges,
    run_step_a,
)
from ai_professor.agents.x_thread import XThreadComposer
from ai_professor.pipeline.tournament import SwissTournament
from ai_professor.search.agent import SearchAgent
from ai_professor.search.dates import parse_cutoff_date
from ai_professor.models.participants import MIN_PARTICIPANTS, min_participants_for_input_mode
from ai_professor.search.arxiv_client import ArxivRateLimitError
from ai_professor.search.references import (
    build_reference_context,
    reference_entry_display,
    step_a_visible_entries,
    step_a_visible_papers,
)
from ai_professor.search.seed_paper import resolve_seed_context
from ai_professor.search.paper_identity import (
    collect_known_seed_identity_keys,
    dedupe_seed_ref_list,
    seed_ref_identity_key,
    seed_identity_keys_from_result,
)


class PipelineOrchestrator:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def run(
        self,
        seed_paper_arg: str | list[str],
        *,
        run_id: str | None = None,
        model_ids: list[str] | None = None,
        on_progress: Callable[[str, dict[str, Any]], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        resume: RunCheckpoint | None = None,
        user_prompt: str | None = None,
        evaluation_mode: EvaluationMode = EvaluationMode.DEFAULT,
        cutoff_date: date | str | None = None,
        hindsight_ground_truth_days: int | None = None,
        input_mode: InputMode = InputMode.GENERATION,
        reconstruction_mode: ReconstructionMode = ReconstructionMode.DEFAULT,
        judge_model_ids: list[str] | None = None,
        composer_seed_count: int | None = None,
        frozen_refs: FrozenRefsBundle | None = None,
        source_run_id: str | None = None,
        cost_tracker: CostTracker | None = None,
    ) -> PipelineResult | list[PipelineResult]:
        input_mode = normalize_input_mode(input_mode)
        reconstruction_mode = normalize_reconstruction_mode(reconstruction_mode)
        if resume is not None and getattr(resume, "reconstruction_mode", None) is not None:
            reconstruction_mode = normalize_reconstruction_mode(resume.reconstruction_mode)
        # Derived Multi-agent runs pass frozen_refs; never let a stale checkpoint
        # mode (often DEFAULT on failed-seed retries) override Multi-agent.
        if frozen_refs is not None:
            reconstruction_mode = ReconstructionMode.MULTI_AGENT
        elif resume is not None:
            for result in resume.benchmark_completed_results or []:
                if normalize_reconstruction_mode(result.reconstruction_mode) == ReconstructionMode.MULTI_AGENT:
                    reconstruction_mode = ReconstructionMode.MULTI_AGENT
                    break
                for case in result.benchmark_cases or []:
                    pid = str(case.proposer_model_id or "")
                    proposer = str(case.proposer or "")
                    if pid == "multi-agent" or proposer == "multi-agent":
                        reconstruction_mode = ReconstructionMode.MULTI_AGENT
                        break
                if reconstruction_mode == ReconstructionMode.MULTI_AGENT:
                    break
        if resume is not None:
            resume.reconstruction_mode = reconstruction_mode
        min_required = min_participants_for_input_mode(
            input_mode,
            reconstruction_mode=reconstruction_mode,
        )
        started_at = datetime.now(timezone.utc)
        if resume is not None:
            model_registry = resume.model_registry
            resume_input_mode = normalize_input_mode(resume.input_mode)
            resume_min = min_participants_for_input_mode(resume_input_mode)
            if len(model_registry) < resume_min:
                raise ValueError(f"At least {resume_min} model(s) are required")
            run_id = resume.run_id
            started_at = resume.started_at or started_at
            evaluation_mode = resume.evaluation_mode
            cutoff_date = resume.cutoff_date or cutoff_date
            hindsight_ground_truth_days = (
                resume.hindsight_ground_truth_days or hindsight_ground_truth_days
            )
        else:
            model_registry = self._settings.registry_for_models(
                model_ids,
                min_participants=min_required,
            )

        if evaluation_mode == EvaluationMode.HINDSIGHT:
            if cutoff_date is None:
                raise ValueError("cutoff_date is required for HindSight mode")
            parsed_cutoff = parse_cutoff_date(cutoff_date)
            cutoff_label = parsed_cutoff.isoformat()
            window_days = (
                hindsight_ground_truth_days or self._settings.hindsight_ground_truth_days
            )
        else:
            parsed_cutoff = None
            cutoff_label = None
            window_days = None

        run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        category = category_for_run(
            input_mode=input_mode,
            evaluation_mode=evaluation_mode,
            reconstruction_mode=reconstruction_mode,
        )
        run_dir = layout_run_dir(
            self._settings.log_output_dir,
            run_id,
            category=category,
            create=True,
        )
        if frozen_refs is None:
            frozen_refs = load_frozen_refs_bundle(run_dir)
        if frozen_refs is not None and source_run_id is None:
            source_run_id = frozen_refs.source_run_id
        if resume is not None and getattr(resume, "source_run_id", None):
            source_run_id = resume.source_run_id or source_run_id

        if resume is not None:
            user_prompt = resume.user_prompt or user_prompt

        audit_logger = AuditLogger(
            run_id,
            run_dir / "audit.jsonl",
            artifacts_dir=layout_artifacts_dir(
                self._settings.large_artifacts_output_dir,
                run_id,
                category=category,
                create=True,
            ),
            threshold_bytes=self._settings.large_output_threshold_bytes,
        )

        def emit(event_type: str, payload: dict[str, Any]) -> None:
            if event_type.startswith("llm_"):
                if on_progress is not None:
                    on_progress(event_type, payload)
                return
            stored_payload = audit_logger.log(event_type, payload)
            if on_progress is not None:
                on_progress(event_type, stored_payload)

        def emit_progress(message: str, **extra: Any) -> None:
            emit("pipeline_progress", {"message": message, **extra})

        emit_progress("Initializing models and literature search")

        def check_cancelled() -> None:
            if should_cancel and should_cancel():
                raise RunCancelledError("Run cancelled by user")

        with OpenRouterClient(
            self._settings,
            stream_emit=on_progress if on_progress is not None else None,
            should_cancel=should_cancel,
            cost_tracker=cost_tracker,
        ) as llm:
            search = SearchAgent(
                self._settings,
                literature_cutoff=parsed_cutoff,
            )
            try:
                check_cancelled()
                if is_reconstruction_mode(input_mode):
                    if resume is not None and resume.benchmark_remaining_seeds:
                        judge_models = (
                            resume.judge_model_ids
                            or judge_model_ids
                            or [self._settings.reconstruction_judge_model]
                        )
                        return self._run_reconstruction(
                            run_id=run_id,
                            run_dir=run_dir,
                            started_at=started_at,
                            llm=llm,
                            search=search,
                            model_registry=model_registry,
                            emit=emit,
                            check_cancelled=check_cancelled,
                            should_cancel=should_cancel,
                            seed_paper_refs=list(resume.benchmark_remaining_seeds),
                            judge_model_ids=judge_models,
                            resume=resume,
                            composer_seed_count=composer_seed_count,
                            reconstruction_mode=reconstruction_mode,
                            frozen_refs=frozen_refs,
                            source_run_id=source_run_id,
                        )
                    if resume is not None:
                        seed_refs = [resume.seed_query]
                    elif isinstance(seed_paper_arg, str):
                        seed_refs = [seed_paper_arg]
                    else:
                        seed_refs = [item for item in seed_paper_arg if item]
                    judge_models = judge_model_ids or [self._settings.reconstruction_judge_model]
                    return self._run_reconstruction(
                        run_id=run_id,
                        run_dir=run_dir,
                        started_at=started_at,
                        llm=llm,
                        search=search,
                        model_registry=model_registry,
                        emit=emit,
                        check_cancelled=check_cancelled,
                        should_cancel=should_cancel,
                        seed_paper_refs=seed_refs,
                        judge_model_ids=judge_models,
                        composer_seed_count=composer_seed_count,
                        reconstruction_mode=reconstruction_mode,
                        frozen_refs=frozen_refs,
                        source_run_id=source_run_id,
                    )

                seed_input = resume.seed_query if resume is not None else seed_paper_arg
                seed_paper, seed_queries, seed_query_label = resolve_seed_context(
                    seed_input,
                    self._settings,
                )
                emit_progress(
                    "Seed paper ready",
                    seed_paper_id=seed_paper.paper_id,
                    seed_paper_title=seed_paper.title,
                )
                if resume is not None:
                    emit(
                        "run_continued",
                        {
                            "seed_paper_id": seed_paper.paper_id,
                            "seed_paper_title": seed_paper.title,
                            "completed_sessions": len(resume.completed_sessions),
                            "partial_session": resume.partial_session.proposer
                            if resume.partial_session
                            else None,
                        },
                    )
                    proposer_order = resume.proposer_order
                    sessions: list[IdeaSessionResult] = list(resume.completed_sessions)
                else:
                    proposer_order = self._random_proposer_order(list(model_registry.keys()))
                    emit(
                        "run_started",
                        {
                            "input_mode": InputMode.GENERATION.value,
                            "seed_paper_id": seed_paper.paper_id,
                            "seed_paper_title": seed_paper.title,
                            "seed_query": seed_query_label,
                            "seed_queries": seed_queries,
                            "user_prompt": user_prompt,
                            "participants": model_registry,
                            "proposer_order": proposer_order,
                            "evaluation_mode": evaluation_mode.value,
                            "cutoff_date": cutoff_label,
                            "hindsight_ground_truth_days": window_days,
                        },
                    )
                    sessions = []
                    save_checkpoint(
                        run_dir,
                        RunCheckpoint(
                            run_id=run_id,
                            seed_query=seed_query_label,
                            seed_paper_id=seed_paper.paper_id,
                            seed_paper_title=seed_paper.title,
                            user_prompt=user_prompt,
                            model_registry=model_registry,
                            proposer_order=proposer_order,
                            started_at=started_at,
                            evaluation_mode=evaluation_mode,
                            cutoff_date=cutoff_label,
                            hindsight_ground_truth_days=window_days,
                        ),
                    )

                cycle = IdeaCycleRunner(
                    self._settings,
                    llm,
                    search,
                    audit=emit,
                    should_cancel=should_cancel,
                )

                if resume is not None and resume.partial_session is not None:
                    check_cancelled()
                    session = cycle.resume_session(
                        resume.partial_session,
                        model_registry=model_registry,
                        seed_paper=seed_paper,
                    )
                    sessions.append(session)
                    self._persist_checkpoint(
                        run_dir,
                        run_id=run_id,
                        seed_query=resume.seed_query,
                        seed_paper=seed_paper,
                        model_registry=model_registry,
                        proposer_order=proposer_order,
                        sessions=sessions,
                        started_at=started_at,
                        user_prompt=user_prompt,
                        evaluation_mode=evaluation_mode,
                        cutoff_date=cutoff_label,
                        hindsight_ground_truth_days=window_days,
                    )

                completed_proposers = {session.proposer for session in sessions}
                remaining_proposers = [
                    slot for slot in proposer_order if slot not in completed_proposers
                ]

                def _run_one_session(proposer_slot: str) -> IdeaSessionResult:
                    check_cancelled()
                    reviewer_slots = [
                        slot for slot in model_registry if slot != proposer_slot
                    ]
                    return cycle.run_session(
                        proposer_slot=proposer_slot,
                        reviewer_slots=reviewer_slots,
                        model_registry=model_registry,
                        seed_paper=seed_paper,
                        user_prompt=user_prompt,
                    )

                session_workers = min(
                    max(1, self._settings.generation_session_concurrency),
                    len(remaining_proposers) or 1,
                )
                if remaining_proposers:
                    if session_workers <= 1:
                        new_sessions = [_run_one_session(slot) for slot in remaining_proposers]
                    else:
                        with ThreadPoolExecutor(max_workers=session_workers) as executor:
                            new_sessions = list(
                                executor.map(_run_one_session, remaining_proposers)
                            )
                    # Preserve configured proposer_order in the accumulated session list.
                    by_proposer = {session.proposer: session for session in sessions}
                    by_proposer.update(
                        {session.proposer: session for session in new_sessions}
                    )
                    sessions = [
                        by_proposer[slot]
                        for slot in proposer_order
                        if slot in by_proposer
                    ]
                    self._persist_checkpoint(
                        run_dir,
                        run_id=run_id,
                        seed_query=resume.seed_query if resume else seed_query_label,
                        seed_paper=seed_paper,
                        model_registry=model_registry,
                        proposer_order=proposer_order,
                        sessions=sessions,
                        started_at=started_at,
                        user_prompt=user_prompt,
                        evaluation_mode=evaluation_mode,
                        cutoff_date=cutoff_label,
                        hindsight_ground_truth_days=window_days,
                    )

                if evaluation_mode == EvaluationMode.HINDSIGHT and parsed_cutoff is not None:
                    sessions = self._score_hindsight_sessions(
                        sessions,
                        search=search,
                        settings=self._settings,
                        cutoff=parsed_cutoff,
                        window_days=window_days or self._settings.hindsight_ground_truth_days,
                        emit=emit,
                        should_cancel=should_cancel,
                    )

                candidate_pool = [session.session_id for session in sessions if session.passed_gate]
                candidates = [session for session in sessions if session.passed_gate]

                check_cancelled()
                use_hindsight_tournament = evaluation_mode == EvaluationMode.HINDSIGHT
                tournament = SwissTournament(
                    llm,
                    search,
                    audit=emit,
                    should_cancel=should_cancel,
                )
                winner_session_id, tournament_matches = tournament.run(
                    candidates,
                    model_registry=model_registry,
                    use_hindsight=use_hindsight_tournament,
                    match_concurrency=self._settings.generation_swiss_match_concurrency,
                    ballot_concurrency=self._settings.generation_swiss_ballot_concurrency,
                )

                completed_at = datetime.now(timezone.utc)
                duration_seconds = (completed_at - started_at).total_seconds()
                x_thread: XThread | None = None
                if evaluation_mode == EvaluationMode.X and winner_session_id:
                    check_cancelled()
                    x_thread = self._compose_x_thread(
                        llm=llm,
                        model_registry=model_registry,
                        sessions=sessions,
                        winner_session_id=winner_session_id,
                        seed_title=seed_paper.title,
                        seed_abstract=seed_paper.abstract,
                        emit=emit,
                    )
                result = PipelineResult(
                    run_id=run_id,
                    started_at=started_at,
                    completed_at=completed_at,
                    duration_seconds=duration_seconds,
                    seed_paper_id=seed_paper.paper_id,
                    seed_paper_title=seed_paper.title,
                    seed_paper_abstract=seed_paper.abstract,
                    seed_query=seed_query_label,
                    input_mode=InputMode.GENERATION,
                    participants=model_registry,
                    sessions=sessions,
                    candidate_pool=candidate_pool,
                    tournament_matches=tournament_matches,
                    winner_session_id=winner_session_id,
                    evaluation_mode=evaluation_mode,
                    cutoff_date=cutoff_label,
                    hindsight_ground_truth_days=window_days,
                    x_thread=x_thread,
                )
                self._write_summary(run_dir, result)
                delete_checkpoint(run_dir)
                emit("run_completed", result.model_dump(mode="json"))
                return result
            finally:
                search.close()

    def _compose_x_thread(
        self,
        *,
        llm: OpenRouterClient,
        model_registry: dict[str, str],
        sessions: list[IdeaSessionResult],
        winner_session_id: str,
        seed_title: str,
        seed_abstract: str,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> XThread | None:
        winner = next(
            (session for session in sessions if session.session_id == winner_session_id),
            None,
        )
        if winner is None:
            return None
        model_id = model_registry.get(winner.proposer) or next(iter(model_registry.values()), None)
        if not model_id:
            return None
        emit(
            "pipeline_progress",
            {
                "message": "Composing faithful 3-post X thread for winner",
                "phase": "x_thread",
                "proposer": winner.proposer,
            },
        )
        composer = XThreadComposer(llm, model_id, slot=winner.proposer)
        thread = composer.compose(
            seed_title=seed_title,
            seed_abstract=seed_abstract,
            idea=winner.final_idea,
        )
        emit(
            "x_thread_composed",
            {
                "proposer": winner.proposer,
                "x_thread": thread.model_dump(mode="json"),
            },
        )
        return thread

    def _run_reconstruction(
        self,
        *,
        run_id: str,
        run_dir: Path,
        started_at: datetime,
        llm: OpenRouterClient,
        search: SearchAgent,
        model_registry: dict[str, str],
        emit: Callable[[str, dict[str, Any]], None],
        check_cancelled: Callable[[], None],
        should_cancel: Callable[[], bool] | None = None,
        seed_paper_refs: list[str],
        judge_model_ids: list[str],
        resume: RunCheckpoint | None = None,
        composer_seed_count: int | None = None,
        reconstruction_mode: ReconstructionMode = ReconstructionMode.DEFAULT,
        frozen_refs: FrozenRefsBundle | None = None,
        source_run_id: str | None = None,
    ) -> list[PipelineResult]:
        reconstruction_mode = normalize_reconstruction_mode(reconstruction_mode)
        if frozen_refs is None:
            frozen_refs = load_frozen_refs_bundle(run_dir)
        if frozen_refs is not None and not source_run_id:
            source_run_id = frozen_refs.source_run_id
        frozen_by_ref = frozen_refs.by_seed_ref() if frozen_refs is not None else {}
        require_frozen = frozen_refs is not None
        if not seed_paper_refs:
            raise ValueError("At least one seed paper is required for reconstruction benchmark")
        if not judge_model_ids:
            raise ValueError("At least one judge model is required for reconstruction benchmark")

        continuing = resume is not None and bool(resume.benchmark_remaining_seeds)
        if continuing and resume is not None:
            proposer_order = list(resume.proposer_order)
            paper_results: list[PipelineResult] = list(resume.benchmark_completed_results)
            all_cases: list[ReconstructionBenchmarkCase] = list(resume.benchmark_all_cases)
            retry_original_refs = list(resume.benchmark_retry_original_refs or seed_paper_refs)
            failed_seeds: list[dict[str, str | int]] = deferred_failed_seeds_for_retry(
                list(resume.benchmark_failed_seeds or []),
                retry_original_refs,
            )
            all_seed_papers = [
                line.strip()
                for line in resume.seed_query.splitlines()
                if line.strip()
            ]
            if not all_seed_papers:
                all_seed_papers = list(seed_paper_refs)
            total_seed_count = len(all_seed_papers)
            emit(
                "run_continued",
                {
                    "input_mode": InputMode.RECONSTRUCTION.value,
                    "reconstruction_mode": reconstruction_mode.value,
                    "completed_papers": len(paper_results),
                    "remaining_papers": len(seed_paper_refs),
                    "total_papers": total_seed_count,
                    "seed_papers": all_seed_papers,
                    "participants": model_registry,
                    "proposer_order": proposer_order,
                    "judge_model_ids": judge_model_ids,
                    "append_mode": bool(resume.benchmark_append_mode),
                },
            )
        else:
            seed_paper_refs = dedupe_seed_ref_list(seed_paper_refs)
            proposer_order = self._random_proposer_order(list(model_registry.keys()))
            paper_results = []
            all_cases = []
            failed_seeds = []
            total_seed_count = len(seed_paper_refs)
            started_payload: dict[str, Any] = {
                "input_mode": InputMode.RECONSTRUCTION.value,
                "reconstruction_mode": reconstruction_mode.value,
                "source_run_id": source_run_id,
                "frozen_refs": bool(frozen_refs),
                "seed_paper_count": total_seed_count,
                "seed_papers": seed_paper_refs,
                "participants": model_registry,
                "proposer_order": proposer_order,
                "judge_model_ids": judge_model_ids,
            }
            if composer_seed_count is not None and composer_seed_count > total_seed_count:
                started_payload["composer_seed_count"] = composer_seed_count
                started_payload["seed_submit_gap"] = composer_seed_count - total_seed_count
            emit("run_started", started_payload)

        primary_judge_model_id = judge_model_ids[0]
        completed_before = len(paper_results)
        completed_identity_keys = collect_known_seed_identity_keys(
            [],
            completed_results=paper_results,
        )
        if not continuing:
            all_seed_papers = list(seed_paper_refs)
            retry_original_refs = []

        for offset, seed_paper_ref in enumerate(seed_paper_refs, start=1):
            if continuing and offset - 1 < len(retry_original_refs):
                original_seed_ref = retry_original_refs[offset - 1]
                paper_index = (
                    all_seed_papers.index(original_seed_ref) + 1
                    if original_seed_ref in all_seed_papers
                    else completed_before + offset
                )
                failure_seed_ref = original_seed_ref
            else:
                paper_index = completed_before + offset
                failure_seed_ref = seed_paper_ref
            ref_identity = seed_ref_identity_key(seed_paper_ref)
            if ref_identity and ref_identity in completed_identity_keys:
                continue
            check_cancelled()
            paper_started_at = datetime.now(timezone.utc)
            emit(
                "pipeline_progress",
                {
                    "message": (
                        f"Paper {paper_index}/{total_seed_count}: "
                        + (
                            f"loading frozen refs for {failure_seed_ref}"
                            if require_frozen
                            else f"resolving references for {failure_seed_ref}"
                        )
                    ),
                    "paper_index": paper_index,
                    "paper_total": total_seed_count,
                    "seed_paper_ref": failure_seed_ref,
                },
            )
            try:
                frozen_context = (
                    frozen_by_ref.get(seed_paper_ref)
                    or frozen_by_ref.get(ref_identity or "")
                )
                used_frozen = frozen_context is not None
                if require_frozen and frozen_context is None:
                    raise ValueError(
                        f"Frozen reference context missing for seed {failure_seed_ref!r}; "
                        "derived Multi-agent runs must not re-resolve refs"
                    )
                if frozen_context is not None:
                    reference_context = frozen_context
                else:
                    reference_context = build_reference_context(
                        seed_paper_ref=seed_paper_ref,
                        settings=self._settings,
                        literature_cutoff=None,
                    )
                target_paper = reference_context.target_paper
                seed_label = target_paper.title if target_paper is not None else seed_paper_ref
                seed_paper_id = target_paper.paper_id if target_paper is not None else seed_paper_ref

                visible_entries = step_a_visible_entries(reference_context)
                step_a_cutoff = parse_cutoff_date(reference_context.step_a_cutoff)
                visible_ids = {entry.anonymous_id for entry in visible_entries}
                all_references = [
                    reference_entry_display(
                        entry,
                        cutoff=step_a_cutoff,
                        visible=entry.anonymous_id in visible_ids,
                    )
                    for entry in reference_context.references
                ]
            except (ValueError, ArxivRateLimitError) as exc:
                emit(
                    "seed_paper_failed",
                    {
                        "paper_index": paper_index,
                        "paper_total": total_seed_count,
                        "seed_paper_ref": failure_seed_ref,
                        "error": str(exc),
                    },
                )
                failed_seeds.append(
                    {
                        "paper_index": paper_index,
                        "seed_paper_ref": failure_seed_ref,
                        "error": str(exc),
                    }
                )
                continue
            emit(
                "references_resolved",
                {
                    "paper_index": paper_index,
                    "paper_total": total_seed_count,
                    "reference_count": len(reference_context.references),
                    "resolved_count": len(reference_context.resolved_papers),
                    "unresolved_count": sum(
                        1 for entry in reference_context.references if entry.resolved is None
                    ),
                    "step_a_visible_count": len(step_a_visible_papers(reference_context)),
                    "hidden_after_cutoff_count": sum(
                        1
                        for item in all_references
                        if item["status"] in {"after_cutoff", "skipped"}
                    ),
                    "step_a_cutoff": reference_context.step_a_cutoff,
                    "seed_paper_id": seed_paper_id,
                    "seed_paper_title": seed_label,
                    "seed_paper_ref": failure_seed_ref,
                    "frozen_refs": used_frozen,
                    "source_run_id": source_run_id if used_frozen else None,
                    "all_references": all_references,
                    "visible_references": [
                        {
                            "anonymous_id": entry.anonymous_id,
                            "title": entry.resolved.title,
                            "published": entry.resolved.published,
                            "url": entry.resolved.url,
                            "paper_id": entry.resolved.paper_id,
                            "abstract": (
                                entry.resolved.abstract[:280] + "..."
                                if len(entry.resolved.abstract) > 280
                                else entry.resolved.abstract
                            ),
                        }
                        for entry in visible_entries
                        if entry.resolved is not None
                    ],
                },
            )

            try:
                # Prefer configured judges in order; content_filter skips that judge
                # model and tries the next — no extra models are introduced.
                ground_truth = extract_ground_truth(
                    reference_context,
                    llm=llm,
                    model_ids=judge_model_ids or [primary_judge_model_id],
                    audit=emit,
                )

                seed_abstract = (
                    (target_paper.abstract if target_paper is not None else "") or ""
                )

                paper_cases: list[ReconstructionBenchmarkCase] = []
                paper_sessions: list[IdeaSessionResult] = []
                paper_matches = []
                if reconstruction_mode == ReconstructionMode.MULTI_AGENT:
                    check_cancelled()
                    case, paper_sessions, paper_matches = run_multi_agent_reconstruction_case(
                        reference_context,
                        seed_title=seed_label,
                        seed_abstract=seed_abstract,
                        llm=llm,
                        search=search,
                        settings=self._settings,
                        model_registry=model_registry,
                        proposer_order=proposer_order,
                        judge_model_ids=judge_model_ids,
                        audit=emit,
                        should_cancel=should_cancel,
                    )
                    # should_cancel wrapper: check_cancelled raises; provide clean lambda
                    paper_cases.append(case)
                    all_cases.append(case)
                else:
                    for proposer_slot in proposer_order:
                        check_cancelled()
                        reconstruction = run_step_a(
                            reference_context,
                            llm=llm,
                            model_id=model_registry[proposer_slot],
                            proposer_slot=proposer_slot,
                            audit=emit,
                        )
                        case = judge_reconstruction_with_judges(
                            seed_label,
                            seed_abstract,
                            reconstruction,
                            llm=llm,
                            judge_model_ids=judge_model_ids,
                            proposer_slot=proposer_slot,
                            proposer_model_id=model_registry[proposer_slot],
                            judge_concurrency=self._settings.reconstruction_judge_concurrency,
                            audit=emit,
                        )
                        paper_cases.append(case)
                        all_cases.append(case)

                paper_summary = aggregate_benchmark_summary(
                    paper_cases,
                    judge_model_ids=judge_model_ids,
                    total_papers=1,
                )
                paper_completed_at = datetime.now(timezone.utc)
                paper_duration_seconds = (
                    paper_completed_at - paper_started_at
                ).total_seconds()
                paper_results.append(
                    PipelineResult(
                        run_id=run_id,
                        started_at=paper_started_at,
                        completed_at=paper_completed_at,
                        duration_seconds=paper_duration_seconds,
                        seed_paper_id=seed_paper_id,
                        seed_paper_title=seed_label,
                        seed_paper_abstract=seed_abstract,
                        seed_query=failure_seed_ref,
                        input_mode=InputMode.RECONSTRUCTION,
                        reconstruction_mode=reconstruction_mode,
                        reference_count=len(reference_context.references),
                        reference_context=reference_context,
                        participants=model_registry,
                        sessions=paper_sessions,
                        candidate_pool=[
                            s.session_id for s in paper_sessions if s.passed_gate
                        ],
                        tournament_matches=paper_matches,
                        winner_session_id=None,
                        benchmark_ground_truth=ground_truth,
                        benchmark_cases=paper_cases,
                        benchmark_summary=paper_summary,
                    )
                )
            except OpenRouterError as exc:
                emit(
                    "seed_paper_failed",
                    {
                        "paper_index": paper_index,
                        "paper_total": total_seed_count,
                        "seed_paper_ref": failure_seed_ref,
                        "error": str(exc),
                    },
                )
                failed_seeds.append(
                    {
                        "paper_index": paper_index,
                        "seed_paper_ref": failure_seed_ref,
                        "error": str(exc),
                    }
                )
                continue
            completed_identity_keys.update(
                seed_identity_keys_from_result(paper_results[-1]),
            )
            if seed_paper_id:
                completed_identity_keys.add(seed_ref_identity_key(seed_paper_id))
            save_benchmark_checkpoint(
                run_dir,
                RunCheckpoint(
                    run_id=run_id,
                    seed_query="\n".join(all_seed_papers),
                    seed_paper_id=paper_results[0].seed_paper_id,
                    seed_paper_title=paper_results[0].seed_paper_title,
                    model_registry=model_registry,
                    proposer_order=proposer_order,
                    started_at=resume.started_at if continuing and resume is not None else started_at,
                    input_mode=InputMode.RECONSTRUCTION,
                    reconstruction_mode=reconstruction_mode,
                    source_run_id=source_run_id,
                    judge_model_ids=judge_model_ids,
                    benchmark_remaining_seeds=seed_paper_refs[offset:],
                    benchmark_completed_results=paper_results,
                    benchmark_all_cases=all_cases,
                    benchmark_failed_seeds=failed_seeds,
                    benchmark_retry_original_refs=retry_original_refs[offset:],
                ),
            )

        if not paper_results:
            detail = failed_seeds[0]["error"] if failed_seeds else "Unknown error"
            raise ValueError(
                f"No seed papers could be prepared for reconstruction ({len(failed_seeds)} failed). "
                f"First error: {detail}"
            )

        benchmark_summary = aggregate_benchmark_summary(
            all_cases,
            judge_model_ids=judge_model_ids,
            total_papers=len(paper_results),
        )
        for result in paper_results:
            result.benchmark_summary = benchmark_summary

        emit(
            "benchmark_completed",
            {
                **benchmark_summary.model_dump(mode="json"),
                "failed_seed_count": len(failed_seeds),
                "failed_seeds": failed_seeds,
                **(
                    {
                        "composer_seed_count": composer_seed_count,
                        "seed_submit_gap": max(0, composer_seed_count - len(all_seed_papers)),
                    }
                    if composer_seed_count is not None and composer_seed_count > len(all_seed_papers)
                    else {}
                ),
            },
        )
        self._write_benchmark_summary(
            run_dir,
            all_seed_papers,
            paper_results,
            benchmark_summary,
            reconstruction_mode=reconstruction_mode,
            source_run_id=source_run_id,
        )
        if failed_seeds:
            save_benchmark_checkpoint(
                run_dir,
                RunCheckpoint(
                    run_id=run_id,
                    seed_query="\n".join(all_seed_papers),
                    seed_paper_id=paper_results[0].seed_paper_id,
                    seed_paper_title=paper_results[0].seed_paper_title,
                    model_registry=model_registry,
                    proposer_order=proposer_order,
                    started_at=resume.started_at if continuing and resume is not None else started_at,
                    input_mode=InputMode.RECONSTRUCTION,
                    reconstruction_mode=reconstruction_mode,
                    source_run_id=source_run_id,
                    judge_model_ids=judge_model_ids,
                    benchmark_remaining_seeds=[
                        str(item["seed_paper_ref"]) for item in failed_seeds
                    ],
                    benchmark_completed_results=paper_results,
                    benchmark_all_cases=all_cases,
                    benchmark_failed_seeds=failed_seeds,
                    benchmark_retry_original_refs=[],
                ),
            )
        else:
            delete_checkpoint(run_dir)
        emit(
            "run_completed",
            {
                "input_mode": InputMode.RECONSTRUCTION.value,
                "benchmark_summary": benchmark_summary.model_dump(mode="json"),
                "results": [item.model_dump(mode="json") for item in paper_results],
            },
        )
        return paper_results

    @staticmethod
    def _write_benchmark_summary(
        run_dir: Path,
        seed_paper_refs: list[str],
        results: list[PipelineResult],
        benchmark_summary: ReconstructionBenchmarkSummary,
        *,
        reconstruction_mode: ReconstructionMode = ReconstructionMode.DEFAULT,
        source_run_id: str | None = None,
    ) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "seed_papers": seed_paper_refs,
            "reconstruction_mode": reconstruction_mode.value,
            "source_run_id": source_run_id,
            "benchmark_summary": benchmark_summary.model_dump(mode="json"),
            "results": [item.model_dump(mode="json") for item in results],
        }
        summary_path = run_dir / "job_summary.json"
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        if results:
            with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
                json.dump(results[0].model_dump(mode="json"), handle, indent=2, ensure_ascii=False)

    @staticmethod
    def _persist_checkpoint(
        run_dir: Path,
        *,
        run_id: str,
        seed_query: str,
        seed_paper,
        model_registry: dict[str, str],
        proposer_order: list[str],
        sessions: list[IdeaSessionResult],
        started_at: datetime,
        user_prompt: str | None = None,
        evaluation_mode: EvaluationMode = EvaluationMode.DEFAULT,
        cutoff_date: str | None = None,
        hindsight_ground_truth_days: int | None = None,
        input_mode: InputMode = InputMode.GENERATION,
    ) -> None:
        save_checkpoint(
            run_dir,
            RunCheckpoint(
                run_id=run_id,
                seed_query=seed_query,
                seed_paper_id=seed_paper.paper_id,
                seed_paper_title=seed_paper.title,
                user_prompt=user_prompt,
                model_registry=model_registry,
                proposer_order=proposer_order,
                completed_sessions=sessions,
                started_at=started_at,
                evaluation_mode=evaluation_mode,
                cutoff_date=cutoff_date,
                hindsight_ground_truth_days=hindsight_ground_truth_days,
                input_mode=input_mode,
            ),
        )

    @staticmethod
    def _score_hindsight_sessions(
        sessions: list[IdeaSessionResult],
        *,
        search: SearchAgent,
        settings: Settings,
        cutoff: date,
        window_days: int,
        emit: Callable[[str, dict[str, Any]], None],
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[IdeaSessionResult]:
        encoder = None
        if settings.hindsight_similarity_backend == HindSightSimilarityBackend.SPECTER2:
            encoder = get_specter2_encoder(settings)
        scored: list[IdeaSessionResult] = []

        def _score_one(session: IdeaSessionResult) -> IdeaSessionResult:
            if should_cancel and should_cancel():
                raise RunCancelledError("Run cancelled by user")
            future_papers = search.find_future_papers(
                session.final_idea,
                cutoff=cutoff,
                window_days=window_days,
            )
            assessment = evaluate_idea_against_future_papers(
                session.final_idea,
                future_papers,
                similarity_threshold=settings.effective_hindsight_similarity_threshold,
                similarity_backend=settings.hindsight_similarity_backend,
                encoder=encoder,
            )
            return session.model_copy(update={"hindsight": assessment})

        workers = min(max(1, settings.generation_session_concurrency), len(sessions) or 1)
        if workers <= 1:
            scored_sessions = [_score_one(session) for session in sessions]
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                scored_sessions = list(executor.map(_score_one, sessions))

        for session in scored_sessions:
            assessment = session.hindsight
            emit(
                "hindsight_scored",
                {
                    "session_id": session.session_id,
                    "proposer": session.proposer,
                    "score": assessment.score if assessment is not None else 0.0,
                    "match_count": assessment.match_count if assessment is not None else 0,
                    "top_matches": [
                        match.model_dump(mode="json")
                        for match in (assessment.top_matches if assessment is not None else [])
                    ],
                },
            )
            scored.append(session)
        return scored

    @staticmethod
    def _random_proposer_order(slots: list[str]) -> list[str]:
        order = slots[:]
        random.shuffle(order)
        return order

    @staticmethod
    def _write_summary(run_dir: Path, result: PipelineResult) -> None:
        summary_path = run_dir / "summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(result.model_dump(mode="json"), handle, indent=2, ensure_ascii=False)

        winner = None
        if result.winner_session_id:
            winner = next(
                (session for session in result.sessions if session.session_id == result.winner_session_id),
                None,
            )
        if winner:
            winner_path = run_dir / "winner.json"
            with winner_path.open("w", encoding="utf-8") as handle:
                json.dump(winner.model_dump(mode="json"), handle, indent=2, ensure_ascii=False)
