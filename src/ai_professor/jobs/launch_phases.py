"""Reconstruction launch phases: seed precheck + title resolve inside a run job."""

from __future__ import annotations

from typing import Any, Callable

from ai_professor.config import Settings
from ai_professor.jobs.exceptions import RunCancelledError
from ai_professor.jobs.run_layout import run_dir as layout_run_dir
from ai_professor.models.enums import EvaluationMode, InputMode
from ai_professor.pipeline.checkpoint import RunCheckpoint, save_checkpoint
from ai_professor.search.arxiv_client import ArxivRateLimitError
from ai_professor.search.paper_identity import dedupe_seed_ref_list
from ai_professor.search.seed_paper import resolve_seed_paper
from ai_professor.search.seed_precheck import (
    SEED_PRECHECK_MIN_READY_RATIO,
    is_precheck_launch_ready,
    precheck_seed_paper,
)


def needs_reconstruction_launch_phases(
    input_mode: InputMode,
    resume: RunCheckpoint | None,
    *,
    is_reconstruction_mode: Callable[[Any], bool],
) -> bool:
    if not is_reconstruction_mode(input_mode):
        return False
    if resume is None:
        return True
    if resume.launch_phase in {"precheck", "resolve"}:
        return True
    if resume.launch_phase == "ready" and not (
        resume.benchmark_remaining_seeds
        or resume.benchmark_completed_results
        or resume.benchmark_all_cases
    ):
        return True
    if resume.benchmark_remaining_seeds or resume.benchmark_completed_results or resume.benchmark_all_cases:
        return False
    return True


def build_launch_checkpoint_base(
    *,
    run_id: str,
    seed_papers: list[str],
    model_ids: list[str],
    settings: Settings,
    input_mode: InputMode,
    judge_model_ids: list[str] | None,
    user_prompt: str | None,
    evaluation_mode: EvaluationMode,
    cutoff_date: str | None,
    hindsight_ground_truth_days: int | None,
    resume: RunCheckpoint | None = None,
    seed_csv_id: str | None = None,
    seed_csv_filename: str | None = None,
) -> RunCheckpoint:
    registry = {
        slot: model_id
        for slot, model_id in (settings.model_registry or {}).items()
        if model_id
    }
    for model_id in model_ids:
        registry.setdefault(model_id, model_id)
    csv_id = (seed_csv_id or (resume.seed_csv_id if resume else None) or "").strip() or None
    csv_name = (
        seed_csv_filename or (resume.seed_csv_filename if resume else None) or ""
    ).strip() or None
    return RunCheckpoint(
        run_id=run_id,
        seed_query=seed_papers[0] if seed_papers else "launch",
        seed_paper_id=(resume.seed_paper_id if resume else "launch"),
        seed_paper_title=(resume.seed_paper_title if resume else "Launch phase"),
        user_prompt=user_prompt,
        model_registry=registry or {model_id: model_id for model_id in model_ids},
        proposer_order=list(model_ids),
        evaluation_mode=evaluation_mode,
        cutoff_date=cutoff_date,
        hindsight_ground_truth_days=hindsight_ground_truth_days,
        input_mode=input_mode,
        judge_model_ids=list(judge_model_ids or (resume.judge_model_ids if resume else [])),
        launch_phase="precheck",
        launch_all_seeds=list(seed_papers),
        launch_precheck_results=list(resume.launch_precheck_results) if resume else [],
        launch_ready_seeds=list(resume.launch_ready_seeds) if resume else [],
        launch_resolved_titles=list(resume.launch_resolved_titles) if resume else [],
        seed_csv_id=csv_id,
        seed_csv_filename=csv_name,
    )


def run_reconstruction_launch_phases(
    *,
    run_id: str,
    seed_papers: list[str],
    model_ids: list[str],
    settings: Settings,
    resume: RunCheckpoint | None = None,
    user_prompt: str | None = None,
    evaluation_mode: EvaluationMode = EvaluationMode.DEFAULT,
    cutoff_date: str | None = None,
    hindsight_ground_truth_days: int | None = None,
    input_mode: InputMode = InputMode.RECONSTRUCTION,
    judge_model_ids: list[str] | None = None,
    seed_csv_id: str | None = None,
    seed_csv_filename: str | None = None,
    is_cancel_requested: Callable[[], bool],
    append_event: Callable[..., None],
    update_job: Callable[..., None],
) -> tuple[list[str], list[str]]:
    """Run seed precheck + title resolve as resumable phases of the job."""
    all_seeds = list(
        (resume.launch_all_seeds if resume and resume.launch_all_seeds else None) or seed_papers
    )
    all_seeds = dedupe_seed_ref_list([paper.strip() for paper in all_seeds if paper.strip()])
    if not all_seeds:
        raise ValueError("At least one seed paper is required")

    checkpoint = build_launch_checkpoint_base(
        run_id=run_id,
        seed_papers=all_seeds,
        model_ids=model_ids,
        settings=settings,
        input_mode=input_mode,
        judge_model_ids=judge_model_ids,
        user_prompt=user_prompt,
        evaluation_mode=evaluation_mode,
        cutoff_date=cutoff_date,
        hindsight_ground_truth_days=hindsight_ground_truth_days,
        resume=resume,
        seed_csv_id=seed_csv_id,
        seed_csv_filename=seed_csv_filename,
    )
    run_dir = layout_run_dir(settings.log_output_dir, run_id, create=True)

    def save() -> None:
        save_checkpoint(run_dir, checkpoint)

    if resume and resume.launch_phase == "ready" and resume.launch_ready_seeds:
        titles = list(resume.launch_resolved_titles)
        ready = list(resume.launch_ready_seeds)
        if len(titles) != len(ready):
            titles = list(ready)
        update_job(
            run_id,
            seed_papers=ready,
            seed_paper=ready[0],
            seed_paper_titles=titles,
            seed_paper_title=titles[0] if len(titles) == 1 else None,
            progress_message="Launch phases complete",
        )
        return ready, titles

    by_ref = {
        str(item.get("seed_ref") or "").strip(): dict(item)
        for item in (checkpoint.launch_precheck_results or [])
        if str(item.get("seed_ref") or "").strip()
    }
    remaining = [paper for paper in all_seeds if paper not in by_ref]
    total = len(all_seeds)
    checked = total - len(remaining)

    started_payload: dict[str, Any] = {
        "seed_papers": all_seeds,
        "total": total,
        "checked": checked,
        "resumed": bool(by_ref),
        "min_ready_ratio": SEED_PRECHECK_MIN_READY_RATIO,
    }
    if checkpoint.seed_csv_id:
        started_payload["seed_csv_id"] = checkpoint.seed_csv_id
        if checkpoint.seed_csv_filename:
            started_payload["seed_csv_filename"] = checkpoint.seed_csv_filename
    append_event(
        run_id,
        "seed_precheck_started",
        started_payload,
        progress_message=(
            f"Prechecking seeds {checked}/{total} "
            f"({int(100 * checked / total) if total else 0}%)"
        ),
        settings=settings,
    )
    checkpoint.launch_phase = "precheck"
    save()

    for paper in remaining:
        if is_cancel_requested():
            checkpoint.launch_precheck_results = [by_ref[ref] for ref in all_seeds if ref in by_ref]
            checkpoint.launch_phase = "precheck"
            save()
            raise RunCancelledError("Run cancelled by user")

        result = precheck_seed_paper(paper, settings=settings, index=checked)
        by_ref[paper] = result
        checked += 1
        checkpoint.launch_precheck_results = [by_ref[ref] for ref in all_seeds if ref in by_ref]
        ready_so_far = sum(1 for item in checkpoint.launch_precheck_results if item.get("ready"))
        pct = int(100 * checked / total) if total else 0
        append_event(
            run_id,
            "seed_precheck_checked",
            {
                "index": checked - 1,
                "checked": checked,
                "total": total,
                "ready_count": ready_so_far,
                "result": result,
                "seed_ref": paper,
                "title": result.get("title") or paper,
            },
            progress_message=f"Prechecking seeds {checked}/{total} ({pct}%)",
            settings=settings,
        )
        if checked == 1 or checked == total or checked % 5 == 0:
            save()

    results = [by_ref[ref] for ref in all_seeds if ref in by_ref]
    ready_seeds = [
        str(item.get("seed_ref") or "").strip()
        for item in results
        if item.get("ready") and str(item.get("seed_ref") or "").strip()
    ]
    ready_count = len(ready_seeds)
    if not is_precheck_launch_ready(ready_count, total):
        ready_pct = int(100 * ready_count / total) if total else 0
        min_pct = int(SEED_PRECHECK_MIN_READY_RATIO * 100)
        checkpoint.launch_precheck_results = results
        checkpoint.launch_phase = "precheck"
        save()
        append_event(
            run_id,
            "seed_precheck_failed",
            {
                "total": total,
                "ready_count": ready_count,
                "failed_count": total - ready_count,
                "ready_ratio": ready_count / total if total else 0.0,
                "min_ready_ratio": SEED_PRECHECK_MIN_READY_RATIO,
                "results": results,
            },
            progress_message=(
                f"Seed precheck failed: {ready_count}/{total} ready "
                f"({ready_pct}%; need ≥ {min_pct}%)"
            ),
            settings=settings,
        )
        raise RuntimeError(
            f"Seed precheck failed: only {ready_count}/{total} seeds ready "
            f"({ready_pct}%; need ≥ {min_pct}%). Fix seeds and continue the run."
        )

    checkpoint.launch_precheck_results = results
    checkpoint.launch_ready_seeds = ready_seeds
    checkpoint.launch_phase = "resolve"
    save()
    append_event(
        run_id,
        "seed_precheck_completed",
        {
            "total": total,
            "ready_count": ready_count,
            "failed_count": total - ready_count,
            "ready_ratio": ready_count / total if total else 0.0,
            "min_ready_ratio": SEED_PRECHECK_MIN_READY_RATIO,
            "ready_seeds": ready_seeds,
            "results": results,
        },
        progress_message=f"Precheck passed: {ready_count}/{total} ready",
        settings=settings,
        job_fields={
            "seed_papers": ready_seeds,
            "seed_paper": ready_seeds[0],
        },
    )

    existing_titles = list(checkpoint.launch_resolved_titles or [])
    titles: list[str] = []
    start_index = 0
    if len(existing_titles) <= len(ready_seeds) and existing_titles and all(existing_titles):
        titles = list(existing_titles[: len(ready_seeds)])
        start_index = len(titles)

    append_event(
        run_id,
        "seed_resolve_started",
        {
            "seed_papers": ready_seeds,
            "total": len(ready_seeds),
            "resolved": start_index,
            "resumed": start_index > 0,
        },
        progress_message=(
            f"Resolving papers {start_index}/{len(ready_seeds)} "
            f"({int(100 * start_index / len(ready_seeds)) if ready_seeds else 0}%)"
        ),
        settings=settings,
    )

    for index in range(start_index, len(ready_seeds)):
        if is_cancel_requested():
            checkpoint.launch_resolved_titles = titles
            checkpoint.launch_phase = "resolve"
            save()
            raise RunCancelledError("Run cancelled by user")

        paper = ready_seeds[index]
        try:
            title = resolve_seed_paper(paper, settings).title
        except ArxivRateLimitError:
            raise
        except ValueError:
            title = paper
        titles.append(title)
        resolved = index + 1
        pct = int(100 * resolved / len(ready_seeds)) if ready_seeds else 0
        append_event(
            run_id,
            "seed_resolve_progress",
            {
                "index": index,
                "resolved": resolved,
                "total": len(ready_seeds),
                "seed_ref": paper,
                "title": title,
            },
            progress_message=f"Resolving papers {resolved}/{len(ready_seeds)} ({pct}%)",
            settings=settings,
        )
        checkpoint.launch_resolved_titles = titles
        if resolved == 1 or resolved == len(ready_seeds) or resolved % 5 == 0:
            save()

    checkpoint.launch_resolved_titles = titles
    checkpoint.launch_ready_seeds = ready_seeds
    checkpoint.launch_phase = "ready"
    save()
    append_event(
        run_id,
        "seed_resolve_completed",
        {
            "seed_papers": ready_seeds,
            "titles": titles,
            "total": len(ready_seeds),
        },
        progress_message=f"Resolved {len(ready_seeds)} seed paper(s)",
        settings=settings,
        job_fields={
            "seed_papers": ready_seeds,
            "seed_paper": ready_seeds[0],
            "seed_paper_titles": titles,
            "seed_paper_title": titles[0] if len(titles) == 1 else None,
        },
    )
    return ready_seeds, titles
