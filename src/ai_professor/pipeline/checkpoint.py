"""Run checkpoint persistence and reconstruction for resume."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ai_professor.agents.reviewer import any_challenge_upheld
from ai_professor.jobs.models import RunEvent
from ai_professor.models.enums import (
    EvaluationMode,
    InputMode,
    ReconstructionMode,
    is_reconstruction_mode,
    normalize_input_mode,
    normalize_reconstruction_mode,
)
from ai_professor.models.schemas import (
    DebateRoundRecord,
    DefenseReport,
    GateBallot,
    IdeaSessionResult,
    PipelineResult,
    ReconstructionBenchmarkCase,
    ReconstructionHypothesisVerdict,
    ReconstructionJudgeVerdict,
    ReconstructionResult,
    ResearchIdea,
    ReviewerRoundReport,
)
from ai_professor.search.paper_identity import dedupe_seed_refs


class PartialSessionState(BaseModel):
    proposer: str
    reviewers: list[str]
    initial_idea: ResearchIdea
    final_idea: ResearchIdea
    rounds: list[DebateRoundRecord] = Field(default_factory=list)
    gate_ballots: list[GateBallot] = Field(default_factory=list)
    phase: Literal["gate", "debate"] = "gate"


class RunCheckpoint(BaseModel):
    run_id: str
    seed_query: str
    seed_paper_id: str
    seed_paper_title: str = ""
    user_prompt: str | None = None
    model_registry: dict[str, str]
    proposer_order: list[str]
    completed_sessions: list[IdeaSessionResult] = Field(default_factory=list)
    partial_session: PartialSessionState | None = None
    started_at: datetime | None = None
    evaluation_mode: EvaluationMode = EvaluationMode.DEFAULT
    cutoff_date: str | None = None
    hindsight_ground_truth_days: int | None = None
    input_mode: InputMode = InputMode.GENERATION
    reconstruction_mode: ReconstructionMode = ReconstructionMode.DEFAULT
    source_run_id: str | None = None
    judge_model_ids: list[str] = Field(default_factory=list)
    benchmark_remaining_seeds: list[str] = Field(default_factory=list)
    benchmark_completed_results: list[PipelineResult] = Field(default_factory=list)
    benchmark_all_cases: list[ReconstructionBenchmarkCase] = Field(default_factory=list)
    benchmark_failed_seeds: list[dict[str, str | int]] = Field(default_factory=list)
    benchmark_retry_original_refs: list[str] = Field(default_factory=list)
    benchmark_append_mode: bool = False
    # Reconstruction launch phases (precheck → resolve) before the paper loop.
    launch_phase: Literal["precheck", "resolve", "ready"] | None = None
    launch_all_seeds: list[str] = Field(default_factory=list)
    launch_precheck_results: list[dict] = Field(default_factory=list)
    launch_ready_seeds: list[str] = Field(default_factory=list)
    launch_resolved_titles: list[str] = Field(default_factory=list)
    seed_csv_id: str | None = None
    seed_csv_filename: str | None = None


def checkpoint_path(run_dir: Path) -> Path:
    return run_dir / "checkpoint.json"


def save_checkpoint(run_dir: Path, checkpoint: RunCheckpoint) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_path(run_dir)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        checkpoint.model_dump_json(indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def load_checkpoint(run_dir: Path) -> RunCheckpoint | None:
    path = checkpoint_path(run_dir)
    if not path.exists():
        return None
    try:
        return RunCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, ValueError):
        return None


def delete_checkpoint(run_dir: Path) -> None:
    path = checkpoint_path(run_dir)
    if path.exists():
        path.unlink()


def can_resume(checkpoint: RunCheckpoint | None) -> bool:
    if checkpoint is None:
        return False
    if checkpoint.launch_phase in {"precheck", "resolve", "ready"}:
        return bool(checkpoint.launch_all_seeds or checkpoint.launch_ready_seeds)
    if checkpoint.benchmark_remaining_seeds:
        # Reconstruction can resume from paper 1 after an interrupt with zero
        # completed papers (e.g. derived Multi-agent with frozen refs).
        if is_reconstruction_mode(checkpoint.input_mode):
            return True
        return bool(checkpoint.benchmark_completed_results or checkpoint.benchmark_all_cases)
    return bool(checkpoint.completed_sessions or checkpoint.partial_session)


def build_launch_checkpoint_from_events(
    run_id: str,
    events: list[RunEvent],
    *,
    seed_papers: list[str] | None = None,
    model_ids: list[str] | None = None,
    judge_model_ids: list[str] | None = None,
    input_mode: InputMode = InputMode.RECONSTRUCTION,
) -> RunCheckpoint | None:
    """Rebuild launch-phase progress from run events when checkpoint.json is missing."""
    if any(
        event.event_type in {"paper_started", "run_started", "benchmark_completed"}
        for event in events
    ):
        # Benchmark already began; launch rebuild is not needed here.
        started = next((e for e in events if e.event_type == "run_started"), None)
        if started is not None:
            return None

    all_seeds = [paper.strip() for paper in (seed_papers or []) if paper and paper.strip()]
    precheck_results: list[dict] = []
    ready_seeds: list[str] = []
    titles: list[str] = []
    phase: Literal["precheck", "resolve", "ready"] | None = None
    seed_csv_id: str | None = None
    seed_csv_filename: str | None = None

    for event in events:
        if event.event_type == "seed_precheck_started":
            phase = "precheck"
            seeds = event.payload.get("seed_papers") or []
            if seeds:
                all_seeds = [str(item).strip() for item in seeds if str(item).strip()]
            csv_id = str(event.payload.get("seed_csv_id") or "").strip() or None
            csv_name = str(event.payload.get("seed_csv_filename") or "").strip() or None
            if csv_id:
                seed_csv_id = csv_id
            if csv_name:
                seed_csv_filename = csv_name
        elif event.event_type == "seed_precheck_checked":
            phase = "precheck"
            item = dict(event.payload.get("result") or event.payload)
            seed_ref = str(item.get("seed_ref") or "").strip()
            if not seed_ref:
                continue
            precheck_results = [
                existing
                for existing in precheck_results
                if str(existing.get("seed_ref") or "").strip() != seed_ref
            ]
            precheck_results.append(item)
        elif event.event_type == "seed_precheck_completed":
            phase = "resolve"
            results = event.payload.get("results") or precheck_results
            precheck_results = [dict(item) for item in results if isinstance(item, dict)]
            ready = event.payload.get("ready_seeds") or []
            ready_seeds = [str(item).strip() for item in ready if str(item).strip()]
            if not ready_seeds:
                ready_seeds = [
                    str(item.get("seed_ref") or "").strip()
                    for item in precheck_results
                    if item.get("ready") and str(item.get("seed_ref") or "").strip()
                ]
        elif event.event_type == "seed_resolve_progress":
            phase = "resolve"
            title = str(event.payload.get("title") or "").strip()
            seed_ref = str(event.payload.get("seed_ref") or "").strip()
            index = int(event.payload.get("resolved") or 0) - 1
            if title and seed_ref:
                while len(titles) < max(index + 1, 0):
                    titles.append("")
                if 0 <= index < len(titles):
                    titles[index] = title
                elif index == len(titles):
                    titles.append(title)
        elif event.event_type == "seed_resolve_completed":
            phase = "ready"
            resolved = event.payload.get("titles") or titles
            titles = [str(item).strip() for item in resolved if str(item).strip()]
            ready = event.payload.get("seed_papers") or ready_seeds
            ready_seeds = [str(item).strip() for item in ready if str(item).strip()]

    if phase is None or not all_seeds:
        return None

    return RunCheckpoint(
        run_id=run_id,
        seed_query=all_seeds[0] if all_seeds else "launch",
        seed_paper_id="launch",
        seed_paper_title="Launch phase",
        model_registry={},
        proposer_order=list(model_ids or []),
        input_mode=normalize_input_mode(input_mode),
        judge_model_ids=list(judge_model_ids or []),
        launch_phase=phase,
        launch_all_seeds=all_seeds,
        launch_precheck_results=precheck_results,
        launch_ready_seeds=ready_seeds,
        launch_resolved_titles=titles,
        seed_csv_id=seed_csv_id,
        seed_csv_filename=seed_csv_filename,
    )


def extract_failed_seeds_from_events(events: list[RunEvent]) -> list[dict[str, str | int]]:
    for event in reversed(events):
        if event.event_type != "benchmark_completed":
            continue
        failed = event.payload.get("failed_seeds") or []
        # Empty failed_seeds on a later "success" summary must not hide earlier
        # seed_paper_failed rows (e.g. paper 109 failed, then a retry pass
        # completed 108 and wrote failed_seeds=[]).
        if not failed:
            continue
        return [
            {
                "paper_index": int(item.get("paper_index") or 0),
                "seed_paper_ref": str(item.get("seed_paper_ref") or ""),
                "error": str(item.get("error") or ""),
            }
            for item in failed
            if str(item.get("seed_paper_ref") or "").strip()
        ]
    by_index: dict[int, dict[str, str | int]] = {}
    for event in events:
        if event.event_type != "seed_paper_failed":
            continue
        ref = str(event.payload.get("seed_paper_ref") or "").strip()
        paper_index = int(event.payload.get("paper_index") or 0)
        if not ref or paper_index <= 0:
            continue
        by_index[paper_index] = {
            "paper_index": paper_index,
            "seed_paper_ref": ref,
            "error": str(event.payload.get("error") or ""),
        }
    completed = _fully_completed_benchmark_paper_indices(events)
    return [
        item
        for paper_index, item in sorted(by_index.items())
        if paper_index not in completed
    ]


def _skipped_seed_keys(events: list[RunEvent]) -> tuple[set[str], set[int]]:
    skipped_refs: set[str] = set()
    skipped_indices: set[int] = set()
    for event in events:
        if event.event_type != "seed_paper_skipped":
            continue
        ref = str(event.payload.get("seed_paper_ref") or "").strip()
        if ref:
            skipped_refs.add(ref)
        paper_index = int(event.payload.get("paper_index") or 0)
        if paper_index > 0:
            skipped_indices.add(paper_index)
    return skipped_refs, skipped_indices


def _filter_out_skipped_seeds(
    failed: list[dict[str, str | int]],
    *,
    skipped_refs: set[str],
    skipped_indices: set[int],
) -> list[dict[str, str | int]]:
    if not skipped_refs and not skipped_indices:
        return failed
    return [
        item
        for item in failed
        if str(item.get("seed_paper_ref") or "") not in skipped_refs
        and int(item.get("paper_index") or 0) not in skipped_indices
    ]


def _fully_completed_benchmark_paper_indices(events: list[RunEvent]) -> set[int]:
    """Paper indices that finished all proposers (not merely references_resolved)."""
    started = next((event for event in events if event.event_type == "run_started"), None)
    if started is None:
        return set()
    proposer_order = [
        str(item).strip()
        for item in (started.payload.get("proposer_order") or [])
        if str(item).strip()
    ]
    if not proposer_order:
        proposer_order = [
            str(key).strip()
            for key in (started.payload.get("participants") or {})
            if str(key).strip()
        ]
    if not proposer_order:
        return set()

    reference_positions = [
        index for index, event in enumerate(events) if event.event_type == "references_resolved"
    ]
    if not reference_positions:
        return set()

    # Retries emit multiple references_resolved for the same index; the latest
    # segment wins so a later failed/incomplete attempt is not masked by an
    # earlier fully-judged pass.
    latest_complete: dict[int, bool] = {}
    expected = set(proposer_order)
    for ref_index, position in enumerate(reference_positions):
        ref_event = events[position]
        paper_index = int(ref_event.payload.get("paper_index") or 0)
        if paper_index <= 0:
            continue
        segment_end = (
            reference_positions[ref_index + 1]
            if ref_index + 1 < len(reference_positions)
            else len(events)
        )
        present = {
            str(event.payload.get("proposer") or "").strip()
            for event in events[position:segment_end]
            if event.event_type == "reconstruction_judged"
            and str(event.payload.get("proposer") or "").strip()
        }
        latest_complete[paper_index] = expected.issubset(present)
    return {index for index, ok in latest_complete.items() if ok}


def reconcile_failed_seeds_from_events(
    events: list[RunEvent],
    *,
    completed_result_count: int | None = None,
) -> list[dict[str, str | int]]:
    skipped_refs, skipped_indices = _skipped_seed_keys(events)
    from_benchmark = extract_failed_seeds_from_events(events)
    if from_benchmark:
        return _filter_out_skipped_seeds(
            from_benchmark,
            skipped_refs=skipped_refs,
            skipped_indices=skipped_indices,
        )

    started = next((event for event in events if event.event_type == "run_started"), None)
    if started is None:
        return []

    seed_papers = [
        str(item).strip()
        for item in (started.payload.get("seed_papers") or [])
        if str(item).strip()
    ]
    if not seed_papers:
        return []

    completed_indices = _fully_completed_benchmark_paper_indices(events)
    completed_indices |= skipped_indices
    if completed_result_count is not None and completed_result_count >= len(seed_papers):
        return []
    if len(completed_indices) >= len(seed_papers):
        return []

    failures_by_index: dict[int, dict[str, object]] = {}
    for event in events:
        if event.event_type != "seed_paper_failed":
            continue
        paper_index = int(event.payload.get("paper_index") or 0)
        if paper_index > 0:
            failures_by_index[paper_index] = event.payload

    outstanding: list[dict[str, str | int]] = []
    for paper_index, seed_ref in enumerate(seed_papers, start=1):
        if paper_index in completed_indices:
            continue
        if seed_ref in skipped_refs:
            continue
        failure = failures_by_index.get(paper_index, {})
        outstanding.append(
            {
                "paper_index": paper_index,
                "seed_paper_ref": seed_ref,
                "error": str(failure.get("error") or "Seed paper not completed"),
            }
        )
    return outstanding


def apply_seed_overrides(
    seed_refs: list[str],
    seed_overrides: dict[str, str] | None,
) -> list[str]:
    if not seed_overrides:
        return list(seed_refs)
    return [seed_overrides.get(ref, ref) for ref in seed_refs]


def apply_seed_overrides_to_checkpoint(
    checkpoint: RunCheckpoint,
    seed_overrides: dict[str, str] | None,
) -> RunCheckpoint:
    if not seed_overrides:
        return checkpoint
    return checkpoint.model_copy(
        update={
            "benchmark_remaining_seeds": apply_seed_overrides(
                checkpoint.benchmark_remaining_seeds,
                seed_overrides,
            ),
        }
    )


def deferred_failed_seeds_for_retry(
    prior_failed: list[dict[str, str | int]],
    retry_original_refs: list[str],
) -> list[dict[str, str | int]]:
    retried = {item.strip() for item in retry_original_refs if item.strip()}
    return [
        {
            "paper_index": int(item.get("paper_index") or 0),
            "seed_paper_ref": str(item.get("seed_paper_ref") or ""),
            "error": str(item.get("error") or ""),
        }
        for item in prior_failed
        if str(item.get("seed_paper_ref") or "") not in retried
    ]


def _dedupe_append_seed_refs(
    existing_seed_papers: list[str],
    new_seed_papers: list[str],
    *,
    completed_results: list[PipelineResult] | None = None,
) -> tuple[list[str], list[str]]:
    return dedupe_seed_refs(
        new_seed_papers,
        existing_refs=existing_seed_papers,
        completed_results=completed_results,
    )


def resolve_reconstruction_mode_for_checkpoint(
    *,
    events: list[RunEvent] | None = None,
    completed_results: list[PipelineResult] | None = None,
    payload: dict | None = None,
) -> ReconstructionMode:
    """Resolve reconstruction mode for resume/append checkpoints.

    Never invent DEFAULT when the run is clearly Multi-agent (run_started,
    completed results, or multi-agent proposer cases). Hardcoding DEFAULT here
    previously caused heal/continue to silently fall back to single-model.
    """
    if payload:
        mode = normalize_reconstruction_mode(payload.get("reconstruction_mode"))
        if mode == ReconstructionMode.MULTI_AGENT:
            return mode
    if events:
        started = next((event for event in events if event.event_type == "run_started"), None)
        if started is not None:
            mode = normalize_reconstruction_mode(started.payload.get("reconstruction_mode"))
            if mode == ReconstructionMode.MULTI_AGENT:
                return mode
    for result in completed_results or []:
        mode = normalize_reconstruction_mode(getattr(result, "reconstruction_mode", None))
        if mode == ReconstructionMode.MULTI_AGENT:
            return ReconstructionMode.MULTI_AGENT
        for case in result.benchmark_cases or []:
            pid = str(getattr(case, "proposer_model_id", "") or "")
            proposer = str(getattr(case, "proposer", "") or "")
            if pid == "multi-agent" or proposer == "multi-agent":
                return ReconstructionMode.MULTI_AGENT
    if payload:
        return normalize_reconstruction_mode(payload.get("reconstruction_mode"))
    if events:
        started = next((event for event in events if event.event_type == "run_started"), None)
        if started is not None:
            return normalize_reconstruction_mode(started.payload.get("reconstruction_mode"))
    return ReconstructionMode.DEFAULT


def build_append_seeds_checkpoint(
    run_id: str,
    *,
    existing_seed_papers: list[str],
    events: list[RunEvent],
    completed_results: list[PipelineResult],
    new_seed_papers: list[str],
) -> RunCheckpoint | None:
    existing = [ref.strip() for ref in existing_seed_papers if ref.strip()]
    if not existing:
        return None

    all_seed_papers, to_add = _dedupe_append_seed_refs(
        existing,
        new_seed_papers,
        completed_results=completed_results,
    )
    if not to_add:
        return None

    started = next((event for event in events if event.event_type == "run_started"), None)
    if started is None:
        return None
    payload = started.payload
    if not is_reconstruction_mode(str(payload.get("input_mode") or "")):
        return None

    model_registry = dict(payload.get("participants") or {})
    if not model_registry:
        return None

    proposer_order = payload.get("proposer_order")
    if not isinstance(proposer_order, list) or not proposer_order:
        proposer_order = list(model_registry.keys())

    judge_model_ids = [
        str(item).strip()
        for item in (payload.get("judge_model_ids") or [])
        if str(item).strip()
    ]

    all_cases: list[ReconstructionBenchmarkCase] = []
    for result in completed_results:
        all_cases.extend(result.benchmark_cases or [])

    first_result = completed_results[0] if completed_results else None
    append_mode = resolve_reconstruction_mode_for_checkpoint(
        events=events,
        completed_results=completed_results,
        payload=payload,
    )
    return RunCheckpoint(
        run_id=run_id,
        seed_query="\n".join(all_seed_papers),
        seed_paper_id=first_result.seed_paper_id if first_result else "",
        seed_paper_title=first_result.seed_paper_title if first_result else "",
        model_registry=model_registry,
        proposer_order=list(proposer_order),
        started_at=started.timestamp,
        input_mode=InputMode.RECONSTRUCTION,
        reconstruction_mode=append_mode,
        judge_model_ids=judge_model_ids,
        benchmark_remaining_seeds=to_add,
        benchmark_completed_results=list(completed_results),
        benchmark_all_cases=all_cases,
        benchmark_failed_seeds=[],
        benchmark_retry_original_refs=[],
        benchmark_append_mode=True,
    )


def build_failed_seeds_retry_checkpoint(
    run_id: str,
    *,
    events: list[RunEvent],
    completed_results: list[PipelineResult],
    seed_overrides: dict[str, str] | None = None,
    seed_refs: list[str] | None = None,
) -> RunCheckpoint | None:
    all_failed_seeds = reconcile_failed_seeds_from_events(
        events,
        completed_result_count=len(completed_results),
    )
    if not all_failed_seeds:
        return None

    retry_targets = all_failed_seeds
    if seed_refs:
        allowed = {item.strip() for item in seed_refs if item.strip()}
        retry_targets = [
            item
            for item in all_failed_seeds
            if str(item.get("seed_paper_ref") or "") in allowed
        ]
    if not retry_targets:
        return None

    started = next((event for event in events if event.event_type == "run_started"), None)
    if started is None:
        return None
    payload = started.payload
    if not is_reconstruction_mode(str(payload.get("input_mode") or "")):
        return None

    seed_papers = [
        str(item).strip()
        for item in (payload.get("seed_papers") or [])
        if str(item).strip()
    ]
    if not seed_papers:
        return None

    model_registry = dict(payload.get("participants") or {})
    if not model_registry:
        return None

    proposer_order = payload.get("proposer_order")
    if not isinstance(proposer_order, list) or not proposer_order:
        proposer_order = list(model_registry.keys())

    judge_model_ids = [
        str(item).strip()
        for item in (payload.get("judge_model_ids") or [])
        if str(item).strip()
    ]

    remaining = apply_seed_overrides(
        [str(item["seed_paper_ref"]) for item in retry_targets],
        seed_overrides,
    )
    all_cases: list[ReconstructionBenchmarkCase] = []
    for result in completed_results:
        all_cases.extend(result.benchmark_cases or [])

    first_result = completed_results[0] if completed_results else None
    # Preserve the original run mode (e.g. multi_agent). Hardcoding DEFAULT here
    # caused failed-seed retries on derived Multi-agent runs to fall back to
    # single-model reconstruction.
    retry_mode = normalize_reconstruction_mode(payload.get("reconstruction_mode"))
    return RunCheckpoint(
        run_id=run_id,
        seed_query="\n".join(seed_papers),
        seed_paper_id=first_result.seed_paper_id if first_result else "",
        seed_paper_title=first_result.seed_paper_title if first_result else "",
        model_registry=model_registry,
        proposer_order=list(proposer_order),
        started_at=started.timestamp,
        input_mode=InputMode.RECONSTRUCTION,
        reconstruction_mode=retry_mode,
        judge_model_ids=judge_model_ids,
        benchmark_remaining_seeds=remaining,
        benchmark_completed_results=list(completed_results),
        benchmark_all_cases=all_cases,
        benchmark_failed_seeds=[
            {
                "paper_index": int(item.get("paper_index") or 0),
                "seed_paper_ref": str(item.get("seed_paper_ref") or ""),
                "error": str(item.get("error") or ""),
            }
            for item in all_failed_seeds
        ],
        benchmark_retry_original_refs=[
            str(item.get("seed_paper_ref") or "") for item in retry_targets
        ],
    )


def save_benchmark_checkpoint(run_dir: Path, checkpoint: RunCheckpoint) -> None:
    save_checkpoint(run_dir, checkpoint)


def find_interrupted_append_event(events: list[RunEvent]) -> RunEvent | None:
    for event in reversed(events):
        if event.event_type == "run_continued" and event.payload.get("append_mode"):
            index = events.index(event)
            if any(
                later.event_type == "benchmark_completed"
                for later in events[index + 1 :]
            ):
                return None
            return event
        if event.event_type in {"benchmark_completed", "run_completed"}:
            break
    return None


def build_interrupted_append_checkpoint_from_events(
    run_id: str,
    *,
    events: list[RunEvent],
    completed_results: list[PipelineResult],
) -> RunCheckpoint | None:
    interrupted = find_interrupted_append_event(events)
    if interrupted is None or not completed_results:
        return None

    payload = interrupted.payload
    all_seeds = [
        str(item).strip()
        for item in (payload.get("seed_papers") or [])
        if str(item).strip()
    ]
    if not all_seeds:
        return None

    completed_count = int(payload.get("completed_papers") or len(completed_results))
    remaining = all_seeds[completed_count:]
    if not remaining:
        return None

    model_registry = dict(payload.get("participants") or {})
    if not model_registry:
        started = next((event for event in events if event.event_type == "run_started"), None)
        if started is None:
            return None
        model_registry = dict(started.payload.get("participants") or {})
    if not model_registry:
        return None

    proposer_order = payload.get("proposer_order")
    if not isinstance(proposer_order, list) or not proposer_order:
        proposer_order = list(model_registry.keys())

    judge_model_ids = [
        str(item).strip()
        for item in (payload.get("judge_model_ids") or [])
        if str(item).strip()
    ]
    if not judge_model_ids:
        started = next((event for event in events if event.event_type == "run_started"), None)
        if started is not None:
            judge_model_ids = [
                str(item).strip()
                for item in (started.payload.get("judge_model_ids") or [])
                if str(item).strip()
            ]

    all_cases: list[ReconstructionBenchmarkCase] = []
    for result in completed_results:
        all_cases.extend(result.benchmark_cases or [])

    first_result = completed_results[0]
    interrupted_mode = resolve_reconstruction_mode_for_checkpoint(
        events=events,
        completed_results=completed_results,
        payload=payload,
    )
    return RunCheckpoint(
        run_id=run_id,
        seed_query="\n".join(all_seeds),
        seed_paper_id=first_result.seed_paper_id,
        seed_paper_title=first_result.seed_paper_title,
        model_registry=model_registry,
        proposer_order=list(proposer_order),
        started_at=interrupted.timestamp,
        input_mode=InputMode.RECONSTRUCTION,
        reconstruction_mode=interrupted_mode,
        judge_model_ids=judge_model_ids,
        benchmark_remaining_seeds=remaining,
        benchmark_completed_results=list(completed_results),
        benchmark_all_cases=all_cases,
        benchmark_failed_seeds=[],
        benchmark_retry_original_refs=[],
        benchmark_append_mode=True,
    )


def build_benchmark_checkpoint_from_events(
    run_id: str,
    events: list[RunEvent],
) -> RunCheckpoint | None:
    started = next((event for event in events if event.event_type == "run_started"), None)
    if started is None:
        return None
    payload = started.payload
    if not is_reconstruction_mode(str(payload.get("input_mode") or "")):
        return None

    seed_papers = [
        str(item).strip()
        for item in (payload.get("seed_papers") or [])
        if str(item).strip()
    ]
    if not seed_papers:
        return None

    model_registry = dict(payload.get("participants") or {})
    if not model_registry:
        return None

    proposer_order = payload.get("proposer_order")
    if not isinstance(proposer_order, list) or not proposer_order:
        proposer_order = list(model_registry.keys())

    judge_model_ids = [
        str(item).strip()
        for item in (payload.get("judge_model_ids") or [])
        if str(item).strip()
    ]

    reference_events = [
        event for event in events if event.event_type == "references_resolved"
    ]
    # Allow resume even with zero completed papers (interrupted mid-paper / before
    # first checkpoint). Derived Multi-agent runs may also resume purely from
    # run_started + frozen_refs without waiting for a finished paper.
    started_at = started.timestamp
    paper_results: list[PipelineResult] = []
    all_cases: list[ReconstructionBenchmarkCase] = []
    best_by_index: dict[int, tuple[PipelineResult, list[ReconstructionBenchmarkCase]]] = {}
    if reference_events:
        reference_positions = [
            index
            for index, event in enumerate(events)
            if event.event_type == "references_resolved"
        ]
        expected_proposers = [str(slot) for slot in proposer_order if str(slot).strip()]

        # Retries can emit multiple references_resolved for the same paper_index.
        # Keep the latest fully-judged segment per index.
        for ref_index, position in enumerate(reference_positions):
            ref_event = events[position]
            paper_index = int(ref_event.payload.get("paper_index") or 0)
            if paper_index <= 0:
                continue
            segment_end = (
                reference_positions[ref_index + 1]
                if ref_index + 1 < len(reference_positions)
                else len(events)
            )
            segment = events[position:segment_end]
            paper_result, paper_cases = _benchmark_paper_from_events(
                run_id=run_id,
                started_at=started_at,
                model_registry=model_registry,
                proposer_order=list(proposer_order),
                judge_model_ids=judge_model_ids,
                ref_payload=ref_event.payload,
                segment=segment,
            )
            if paper_result is None:
                continue
            present = {str(case.proposer) for case in paper_cases if str(case.proposer).strip()}
            if expected_proposers and not set(expected_proposers).issubset(present):
                continue
            best_by_index[paper_index] = (paper_result, paper_cases)

        for paper_index in sorted(best_by_index):
            paper_result, paper_cases = best_by_index[paper_index]
            paper_results.append(paper_result)
            all_cases.extend(paper_cases)

    completed_indices = set(best_by_index)
    remaining = [
        seed
        for paper_index, seed in enumerate(seed_papers, start=1)
        if paper_index not in completed_indices
    ]
    if not remaining:
        return None

    failed_seeds = [
        {
            "paper_index": int(item.get("paper_index") or 0),
            "seed_paper_ref": str(item.get("seed_paper_ref") or ""),
            "error": str(item.get("error") or ""),
        }
        for event in events
        if event.event_type == "seed_paper_failed"
        for item in [event.payload]
    ]

    first_ref = reference_events[0].payload if reference_events else {}
    source_run_id = str(payload.get("source_run_id") or "").strip() or None
    return RunCheckpoint(
        run_id=run_id,
        seed_query="\n".join(seed_papers),
        seed_paper_id=str(first_ref.get("seed_paper_id") or ""),
        seed_paper_title=str(first_ref.get("seed_paper_title") or ""),
        model_registry=model_registry,
        proposer_order=list(proposer_order),
        started_at=started_at,
        input_mode=InputMode.RECONSTRUCTION,
        reconstruction_mode=normalize_reconstruction_mode(
            payload.get("reconstruction_mode")
        ),
        source_run_id=source_run_id,
        judge_model_ids=judge_model_ids,
        benchmark_remaining_seeds=remaining,
        benchmark_completed_results=paper_results,
        benchmark_all_cases=all_cases,
        benchmark_failed_seeds=failed_seeds,
    )


def _benchmark_paper_from_events(
    *,
    run_id: str,
    started_at: datetime,
    model_registry: dict[str, str],
    proposer_order: list[str],
    judge_model_ids: list[str],
    ref_payload: dict,
    segment: list[RunEvent],
) -> tuple[PipelineResult | None, list[ReconstructionBenchmarkCase]]:
    ground_truth: ResearchIdea | None = None
    for event in segment:
        if event.event_type != "ground_truth_extracted":
            continue
        raw = event.payload.get("ground_truth")
        if isinstance(raw, dict):
            ground_truth = ResearchIdea.model_validate(raw)

    judged_by_proposer: dict[str, list[dict]] = {}
    for event in segment:
        if event.event_type != "reconstruction_judged":
            continue
        proposer = str(event.payload.get("proposer") or "")
        if not proposer:
            continue
        judged_by_proposer.setdefault(proposer, []).append(event.payload)

    if not judged_by_proposer:
        return None, []

    from ai_professor.evaluation.reconstruction_benchmark import aggregate_benchmark_summary

    paper_cases: list[ReconstructionBenchmarkCase] = []
    for proposer in proposer_order:
        payloads = judged_by_proposer.get(proposer)
        if not payloads:
            continue
        reconstruction = ReconstructionResult.model_validate(payloads[0]["reconstruction"])
        verdicts = [
            ReconstructionJudgeVerdict(
                judge_slot=str(item.get("judge_slot") or "judge"),
                judge_model_id=str(item.get("judge_model_id") or ""),
                verdict=str(item.get("verdict") or "no_match"),
                matched_hypothesis_id=item.get("matched_hypothesis_id"),
                hypothesis_verdicts=[
                    ReconstructionHypothesisVerdict.model_validate(entry)
                    for entry in (item.get("hypothesis_verdicts") or [])
                ],
                rationale=str(item.get("rationale") or ""),
            )
            for item in payloads
        ]
        paper_cases.append(
            ReconstructionBenchmarkCase(
                proposer=proposer,
                proposer_model_id=str(payloads[0].get("proposer_model_id") or model_registry.get(proposer, "")),
                reconstruction=reconstruction,
                verdicts=verdicts,
                match_rate=float(payloads[0].get("match_rate") or 0.0),
                match_count=int(payloads[0].get("match_count") or 0),
            )
        )

    if not paper_cases:
        return None, []

    paper_summary = aggregate_benchmark_summary(
        paper_cases,
        judge_model_ids=judge_model_ids,
        total_papers=1,
    )
    seed_ref = str(ref_payload.get("seed_paper_ref") or "")
    seed_id = str(ref_payload.get("seed_paper_id") or seed_ref)
    seed_title = str(ref_payload.get("seed_paper_title") or seed_ref)
    seed_abstract = ""
    for payloads in judged_by_proposer.values():
        if payloads:
            seed_abstract = str(payloads[0].get("seed_paper_abstract") or "")
            if seed_abstract:
                break
    if not seed_abstract and ground_truth is not None:
        seed_abstract = ground_truth.summary
    from ai_professor.pipeline.benchmark_repropose import reference_context_from_audit_payload

    reference_context = reference_context_from_audit_payload(
        ref_payload,
        seed_paper_id=seed_id,
        seed_paper_title=seed_title,
        seed_paper_abstract=seed_abstract,
    )
    paper_mode = ReconstructionMode.DEFAULT
    for case in paper_cases:
        pid = str(case.proposer_model_id or "")
        proposer = str(case.proposer or "")
        if pid == "multi-agent" or proposer == "multi-agent":
            paper_mode = ReconstructionMode.MULTI_AGENT
            break
    paper_result = PipelineResult(
        run_id=run_id,
        started_at=started_at,
        seed_paper_id=seed_id,
        seed_paper_title=seed_title,
        seed_paper_abstract=seed_abstract,
        seed_query=seed_ref,
        input_mode=InputMode.RECONSTRUCTION,
        reconstruction_mode=paper_mode,
        reference_count=int(ref_payload.get("reference_count") or 0),
        reference_context=reference_context,
        participants=model_registry,
        sessions=[],
        candidate_pool=[],
        tournament_matches=[],
        winner_session_id=None,
        benchmark_ground_truth=ground_truth,
        benchmark_cases=paper_cases,
        benchmark_summary=paper_summary,
    )
    return paper_result, paper_cases


def build_checkpoint_from_events(run_id: str, events: list[RunEvent]) -> RunCheckpoint | None:
    started = next((event for event in events if event.event_type == "run_started"), None)
    if started is None:
        return None

    payload = started.payload
    model_registry = dict(payload.get("participants") or {})
    if not model_registry:
        return None

    completed_sessions = _completed_sessions_from_events(events)
    proposer_order = payload.get("proposer_order")
    if not isinstance(proposer_order, list) or not proposer_order:
        proposer_order = _infer_proposer_order(
            events,
            model_registry,
            completed_sessions,
        )

    partial_session = _detect_partial_session(events, completed_sessions)
    if not completed_sessions and partial_session is None:
        return None

    return RunCheckpoint(
        run_id=run_id,
        seed_query=str(payload.get("seed_query") or payload.get("seed_paper_id") or ""),
        seed_paper_id=str(payload.get("seed_paper_id") or ""),
        seed_paper_title=str(payload.get("seed_paper_title") or ""),
        model_registry=model_registry,
        proposer_order=list(proposer_order),
        completed_sessions=completed_sessions,
        partial_session=partial_session,
        started_at=started.timestamp,
        evaluation_mode=EvaluationMode(str(payload.get("evaluation_mode") or EvaluationMode.DEFAULT)),
        cutoff_date=payload.get("cutoff_date"),
        hindsight_ground_truth_days=payload.get("hindsight_ground_truth_days"),
        input_mode=normalize_input_mode(str(payload.get("input_mode") or InputMode.GENERATION)),
        reconstruction_mode=normalize_reconstruction_mode(
            payload.get("reconstruction_mode")
        ),
    )


def _completed_sessions_from_events(events: list[RunEvent]) -> list[IdeaSessionResult]:
    started = next((event for event in events if event.event_type == "run_started"), None)
    default_seed_paper_id = (
        str(started.payload.get("seed_paper_id") or "") if started is not None else ""
    )
    sessions: list[IdeaSessionResult] = []
    seen: set[str] = set()
    for event in events:
        if event.event_type == "session_completed":
            payload = event.payload
            proposer = str(payload.get("proposer") or "")
            if proposer in seen:
                continue
            session = IdeaSessionResult.model_validate(payload)
            sessions.append(session)
            seen.add(proposer)
            continue
        if event.event_type != "reconstruction_completed":
            continue
        payload = event.payload
        proposer = str(payload.get("proposer") or "")
        if proposer in seen:
            continue
        session = _session_from_reconstruction_completed(
            payload,
            seed_paper_id=str(payload.get("seed_paper_id") or default_seed_paper_id),
        )
        if session is None:
            continue
        sessions.append(session)
        seen.add(proposer)
    return sessions


def _session_from_reconstruction_completed(
    payload: dict,
    *,
    seed_paper_id: str = "",
) -> IdeaSessionResult | None:
    proposer = str(payload.get("proposer") or "")
    final_idea = payload.get("final_idea")
    if not proposer or not isinstance(final_idea, dict):
        return None
    from ai_professor.models.enums import ImportanceLevel

    idea = ResearchIdea.model_validate(final_idea)
    resolved_seed = str(payload.get("seed_paper_id") or seed_paper_id or "")
    return IdeaSessionResult(
        session_id=str(payload.get("session_id") or ""),
        proposer=proposer,
        reviewers=[],
        seed_paper_id=resolved_seed,
        initial_idea=idea,
        final_idea=idea,
        rounds=[],
        gate_ballots=[],
        passed_gate=True,
        aggregate_importance=ImportanceLevel.MEDIUM,
    )


def _infer_proposer_order(
    events: list[RunEvent],
    model_registry: dict[str, str],
    completed_sessions: list[IdeaSessionResult],
) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    for session in completed_sessions:
        if session.proposer not in seen:
            ordered.append(session.proposer)
            seen.add(session.proposer)

    for event in events:
        if event.event_type == "idea_generated":
            proposer = str(event.payload.get("proposer") or "")
            if proposer and proposer not in seen:
                ordered.append(proposer)
                seen.add(proposer)
            continue
        if event.event_type != "reconstruction_completed":
            continue
        proposer = str(event.payload.get("proposer") or "")
        if proposer and proposer not in seen:
            ordered.append(proposer)
            seen.add(proposer)

    remaining = sorted(slot for slot in model_registry if slot not in seen)
    ordered.extend(remaining)
    return ordered


def _detect_partial_session(
    events: list[RunEvent],
    completed_sessions: list[IdeaSessionResult],
) -> PartialSessionState | None:
    completed_proposers = {session.proposer for session in completed_sessions}
    in_progress: str | None = None
    initial_idea: ResearchIdea | None = None

    for event in events:
        if event.event_type != "idea_generated":
            continue
        proposer = str(event.payload.get("proposer") or "")
        if not proposer or proposer in completed_proposers:
            continue
        in_progress = proposer
        initial_idea = ResearchIdea.model_validate(event.payload["idea"])

    if in_progress is None or initial_idea is None:
        return None

    reviewers = _reviewer_slots_for_proposer(events, in_progress, completed_sessions)
    rounds, final_idea = _rebuild_rounds(events, in_progress, initial_idea)
    gate_ballots = _gate_ballots_for_proposer(events, in_progress)
    phase: Literal["gate", "debate"] = (
        "gate" if _debate_finished(events, in_progress) else "debate"
    )

    return PartialSessionState(
        proposer=in_progress,
        reviewers=reviewers,
        initial_idea=initial_idea,
        final_idea=final_idea,
        rounds=rounds,
        gate_ballots=gate_ballots,
        phase=phase,
    )


def _reviewer_slots_for_proposer(
    events: list[RunEvent],
    proposer: str,
    completed_sessions: list[IdeaSessionResult],
) -> list[str]:
    for session in completed_sessions:
        if session.proposer == proposer:
            return list(session.reviewers)

    for event in events:
        if event.event_type != "session_completed":
            continue
        if event.payload.get("proposer") == proposer:
            return list(event.payload.get("reviewers") or [])

    started = next((event for event in events if event.event_type == "run_started"), None)
    participants = list((started.payload.get("participants") or {}).keys()) if started else []
    return [slot for slot in participants if slot != proposer]


def _rebuild_rounds(
    events: list[RunEvent],
    proposer: str,
    initial_idea: ResearchIdea,
) -> tuple[list[DebateRoundRecord], ResearchIdea]:
    reports: dict[int, list[ReviewerRoundReport]] = {}
    defenses: dict[int, DefenseReport] = {}

    for event in events:
        payload = event.payload
        if payload.get("proposer") != proposer:
            continue
        if event.event_type == "reviewer_report":
            round_index = int(payload.get("round") or 1)
            reports.setdefault(round_index, []).append(
                ReviewerRoundReport.model_validate(payload["report"])
            )
        elif event.event_type == "defense_round":
            round_index = int(payload.get("round") or 1)
            defenses[round_index] = DefenseReport.model_validate(payload["defense"])

    current = initial_idea
    rounds: list[DebateRoundRecord] = []
    for round_index in sorted(set(reports) | set(defenses)):
        if round_index not in reports:
            continue
        idea_snapshot = current
        defense = defenses.get(round_index)
        early_stop = not any_challenge_upheld(reports[round_index])
        if defense is not None and defense.revised_idea is not None:
            current = defense.revised_idea
        rounds.append(
            DebateRoundRecord(
                round_index=round_index,
                idea_snapshot=idea_snapshot,
                search_evidence=[],
                reviewer_reports=reports[round_index],
                defense=defense,
                early_stop=early_stop,
            )
        )
    return rounds, current


def _gate_ballots_for_proposer(events: list[RunEvent], proposer: str) -> list[GateBallot]:
    ballots: list[GateBallot] = []
    seen: set[str] = set()
    for event in events:
        if event.event_type != "gate_ballot":
            continue
        payload = event.payload
        if payload.get("proposer") != proposer:
            continue
        ballot = GateBallot.model_validate(payload["ballot"])
        if ballot.reviewer in seen:
            continue
        ballots.append(ballot)
        seen.add(ballot.reviewer)
    return ballots


def _debate_finished(events: list[RunEvent], proposer: str) -> bool:
    return any(
        event.event_type == "review_round" and event.payload.get("proposer") == proposer
        for event in events
    )
