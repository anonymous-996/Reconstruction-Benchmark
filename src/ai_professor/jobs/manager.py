"""In-memory run job manager with background execution."""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

from ai_professor.config import Settings, get_settings
from ai_professor.evaluation.reconstruction_benchmark import refresh_benchmark_results_scores
from ai_professor.jobs.api_slimming import build_api_run_job, slim_session_rounds_for_api
from ai_professor.jobs.exceptions import RunCancelledError
from ai_professor.jobs.models import (
    AppendJudgeResponse,
    FailedSeedInfo,
    RunEvent,
    RunJob,
    RunStatus,
    RunStreamDelta,
    RunSummary,
)
from ai_professor.jobs.stream_events import dedupe_resumed_stream_events
from ai_professor.llm.openrouter import OpenRouterClient
from ai_professor.llm.cost_tracker import CostTracker
from ai_professor.logging.audit import AuditLogger
from ai_professor.models.schemas import PipelineResult, ReconstructionBenchmarkSummary, TournamentMatchResult
from ai_professor.pipeline.benchmark_rejudge import append_judge_to_results
from ai_professor.pipeline.benchmark_repropose import (
    append_proposer_to_results,
    existing_proposer_model_ids,
    hydrate_results_with_audit_references,
    proposer_fully_applied,
)
from ai_professor.pipeline.checkpoint import (
    RunCheckpoint,
    apply_seed_overrides_to_checkpoint,
    build_append_seeds_checkpoint,
    build_benchmark_checkpoint_from_events,
    build_checkpoint_from_events,
    build_failed_seeds_retry_checkpoint,
    build_interrupted_append_checkpoint_from_events,
    build_launch_checkpoint_from_events,
    can_resume,
    reconcile_failed_seeds_from_events,
    load_checkpoint,
    save_benchmark_checkpoint,
    save_checkpoint,
)
from ai_professor.pipeline.orchestrator import PipelineOrchestrator
from ai_professor.pipeline.tournament import has_judge_position_bias_in_matches
from ai_professor.jobs.run_layout import (
    allocate_run_dir,
    artifacts_dir as layout_artifacts_dir,
    category_for_run,
    infer_category,
    iter_run_marker_files,
    run_dir as layout_run_dir,
)
from ai_professor.jobs.ui_preferences import UiPreferencesStore
from ai_professor.jobs.research_field import resolve_research_field
from ai_professor.logging.spill import maybe_spill_payload, resolve_spilled_payload
from ai_professor.models.enums import (
    EvaluationMode,
    InputMode,
    ReconstructionMode,
    is_reconstruction_mode,
    normalize_input_mode,
    normalize_reconstruction_mode,
)
from ai_professor.models.participants import (
    MIN_PARTICIPANTS,
    min_participants_for_input_mode,
    normalize_model_id,
)
from ai_professor.search.arxiv_client import ArxivRateLimitError
from ai_professor.search.csv_seeds import (
    copy_csv_into_run_dir,
    resolve_run_csv_file,
    resolve_run_csv_meta,
)
from ai_professor.search.seed_paper import normalize_seed_queries, resolve_seed_paper
from ai_professor.search.paper_identity import dedupe_seed_ref_list
from ai_professor.jobs.launch_phases import (
    needs_reconstruction_launch_phases,
    run_reconstruction_launch_phases,
)

logger = logging.getLogger(__name__)


def _seed_papers_from_payload(
    *,
    seed_papers: list[str] | None = None,
    seed_query: str | None = None,
    seed_queries: list[str] | None = None,
) -> list[str]:
    """Normalize seed paper refs from persisted run metadata."""
    cleaned = [paper.strip() for paper in (seed_papers or []) if paper and paper.strip()]
    if len(cleaned) > 1:
        return cleaned
    if seed_queries:
        queries = [query.strip() for query in seed_queries if query and query.strip()]
        if queries:
            return queries
    query_text = (seed_query or (cleaned[0] if cleaned else "")).strip()
    if not query_text:
        return []
    try:
        return normalize_seed_queries(query_text)
    except ValueError:
        return []


def _is_combined_seed_title(title: str) -> bool:
    text = title.strip()
    if not text:
        return False
    return bool(re.fullmatch(r"\d+\s+seed\s+papers", text, re.IGNORECASE))


def _seed_paper_titles_for(
    papers: list[str],
    *,
    existing: list[str] | None = None,
    settings: Settings | None = None,
    resolve_missing: bool = True,
) -> list[str]:
    if not papers:
        return []
    cleaned_existing = [title.strip() for title in (existing or []) if title and title.strip()]
    if len(cleaned_existing) == len(papers) and all(
        not _is_combined_seed_title(title) for title in cleaned_existing
    ):
        return cleaned_existing
    if len(papers) == 1 and cleaned_existing and not _is_combined_seed_title(cleaned_existing[0]):
        return cleaned_existing[:1]
    # Offline / startup path: never block on Semantic Scholar / ArXiv lookups.
    # Existing titles were not usable above, so fall back to the raw seed refs.
    if not resolve_missing:
        return list(papers)
    try:
        settings = settings or get_settings()
        return _resolve_display_titles(papers, settings)
    except Exception:
        return cleaned_existing or list(papers)


def _resolve_display_titles(papers: list[str], settings: Settings | None = None) -> list[str]:
    """Resolve seed paper titles for display; matches pipeline resolution."""
    return [event["title"] for event in resolve_seed_papers_with_progress(papers, settings) if event["type"] == "resolved"]


def resolve_seed_papers_with_progress(
    papers: list[str],
    settings: Settings | None = None,
) -> Iterator[dict[str, Any]]:
    """Resolve seed paper titles one-by-one, yielding progress events."""
    settings = settings or get_settings()
    cleaned = [paper.strip() for paper in papers if paper and paper.strip()]
    total = len(cleaned)
    titles: list[str] = []
    for index, paper in enumerate(cleaned):
        yield {
            "type": "progress",
            "index": index,
            "total": total,
            "resolved": index,
            "seed_ref": paper,
        }
        try:
            title = resolve_seed_paper(paper, settings).title
        except ArxivRateLimitError as exc:
            yield {"type": "error", "message": str(exc), "index": index, "total": total}
            return
        except ValueError:
            title = paper
        titles.append(title)
        yield {
            "type": "resolved",
            "index": index,
            "total": total,
            "resolved": index + 1,
            "seed_ref": paper,
            "title": title,
        }
    yield {"type": "complete", "titles": titles, "total": total}


def _collect_seed_paper_titles(job: RunJob) -> list[str]:
    if job.seed_paper_titles:
        return list(job.seed_paper_titles)
    from_results = [item.seed_paper_title for item in job.results if item.seed_paper_title]
    if from_results:
        return from_results
    if job.seed_paper_title:
        return [job.seed_paper_title]
    return []


def _seed_papers_from_results(results: list[PipelineResult]) -> list[str]:
    return [item.seed_query.strip() for item in results if item.seed_query and item.seed_query.strip()]


def _canonical_seed_papers_for_job(job: RunJob) -> list[str]:
    papers = job.seed_papers or ([job.seed_paper] if job.seed_paper else [])
    cleaned = [paper.strip() for paper in papers if paper and paper.strip()]
    from_results = _seed_papers_from_results(list(job.results or []))
    if len(from_results) > len(cleaned):
        return from_results
    return cleaned


def _canonical_seed_paper_titles_for_job(job: RunJob) -> list[str]:
    papers = _canonical_seed_papers_for_job(job)
    titles = [title.strip() for title in (job.seed_paper_titles or []) if title and title.strip()]
    from_results = [
        item.seed_paper_title.strip()
        for item in (job.results or [])
        if item.seed_paper_title and item.seed_paper_title.strip()
    ]
    if len(from_results) >= len(papers) and len(from_results) > len(titles):
        return from_results[: len(papers)] if papers else from_results
    if len(titles) == len(papers):
        return titles
    if len(from_results) == len(papers):
        return from_results
    return titles


def _sync_job_seed_metadata(job: RunJob) -> None:
    papers = _canonical_seed_papers_for_job(job)
    if not papers:
        return
    titles = _canonical_seed_paper_titles_for_job(job)
    job.seed_papers = papers
    job.seed_paper = papers[0]
    if len(titles) == len(papers):
        job.seed_paper_titles = titles
        job.seed_paper_title = titles[0] if len(titles) == 1 else None


class RunJobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, RunJob] = {}
        self._lock = threading.Lock()
        self._subscribers: dict[str, list[threading.Condition]] = {}
        self._cancel_requested: set[str] = set()
        self._cost_trackers: dict[str, CostTracker] = {}
        self._deleted_run_ids: set[str] = set()
        self._deleted_runs_path: Path | None = None
        self._ui_preferences: UiPreferencesStore | None = None

    def list_jobs(self) -> list[RunJob]:
        with self._lock:
            jobs = list(self._jobs.values())
        jobs.sort(key=lambda job: job.created_at, reverse=True)
        return jobs

    def list_job_summaries(self) -> list[RunSummary]:
        try:
            settings = get_settings()
        except Exception:
            settings = None
        with self._lock:
            jobs = list(self._jobs.values())
        jobs.sort(key=lambda job: job.created_at, reverse=True)
        summaries: list[RunSummary] = []
        for job in jobs:
            self._ensure_seed_paper_titles(job)
            continuable = False
            retryable_failed_seeds: list[FailedSeedInfo] = []
            if settings is not None:
                retryable_failed_seeds = self._retryable_failed_seeds(job, settings)
                if job.status in {RunStatus.FAILED, RunStatus.CANCELLED}:
                    if not job.results and job.result is None:
                        continuable = self._compute_continuable(job, settings)
                elif job.status == RunStatus.COMPLETED and retryable_failed_seeds:
                    continuable = True
            summary = self._job_to_summary(
                job,
                continuable=continuable,
                retryable_failed_seeds=retryable_failed_seeds,
            )
            summaries.append(self._apply_live_status_to_summary(summary, settings=settings))
        return summaries

    @staticmethod
    def _logs_root(settings: Settings | None = None) -> Path:
        if settings is not None:
            return settings.log_output_dir
        try:
            return get_settings().log_output_dir
        except Exception:
            return _default_log_output_dir()

    @staticmethod
    def _artifacts_root(settings: Settings | None = None) -> Path:
        if settings is not None:
            return settings.large_artifacts_output_dir
        try:
            return get_settings().large_artifacts_output_dir
        except Exception:
            return _default_log_output_dir().parent / "data" / "artifacts"

    @classmethod
    def _run_dir(
        cls,
        run_id: str,
        settings: Settings | None = None,
        *,
        category: str | None = None,
        create: bool = False,
    ) -> Path:
        return layout_run_dir(cls._logs_root(settings), run_id, category=category, create=create)

    @classmethod
    def _artifacts_dir(
        cls,
        run_id: str,
        settings: Settings | None = None,
        *,
        category: str | None = None,
        create: bool = False,
    ) -> Path:
        from ai_professor.jobs.run_layout import infer_category

        if category is None:
            category = infer_category(cls._logs_root(settings), run_id)
        return layout_artifacts_dir(
            cls._artifacts_root(settings),
            run_id,
            category=category,
            create=create,
        )

    @staticmethod
    def _live_status_path(run_id: str, *, settings: Settings | None = None) -> Path:
        return RunJobManager._run_dir(run_id, settings) / "live_status.json"

    @classmethod
    def _read_live_status(
        cls,
        run_id: str,
        *,
        settings: Settings | None = None,
    ) -> dict[str, Any] | None:
        try:
            path = cls._live_status_path(run_id, settings=settings)
        except Exception:
            return None
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        status = str(payload.get("status") or "").strip().lower()
        if status != RunStatus.RUNNING.value:
            return None
        return payload

    @classmethod
    def _apply_live_status_to_summary(
        cls,
        summary: RunSummary,
        *,
        settings: Settings | None = None,
    ) -> RunSummary:
        live = cls._read_live_status(summary.run_id, settings=settings)
        if live is None:
            return summary
        progress = str(live.get("progress_message") or "").strip()
        summary.status = RunStatus.RUNNING
        if progress:
            summary.progress_message = progress
        summary.updated_at = datetime.now(timezone.utc)
        summary.completed_at = None
        return summary

    @classmethod
    def _apply_live_status_to_job(
        cls,
        job: RunJob,
        *,
        settings: Settings | None = None,
    ) -> RunJob:
        live = cls._read_live_status(job.run_id, settings=settings)
        if live is None:
            return job
        progress = str(live.get("progress_message") or "").strip()
        job.status = RunStatus.RUNNING
        if progress:
            job.progress_message = progress
        job.updated_at = datetime.now(timezone.utc)
        job.completed_at = None
        job.error = None
        return job

    @staticmethod
    def _collect_tournament_matches_for_bias(job: RunJob) -> list[TournamentMatchResult]:
        matches: list[TournamentMatchResult] = []
        for event in dedupe_resumed_stream_events(list(job.events or [])):
            if event.event_type != "tournament_match":
                continue
            raw = (event.payload or {}).get("match")
            if not isinstance(raw, dict):
                continue
            try:
                matches.append(TournamentMatchResult.model_validate(raw))
            except ValueError:
                continue
        if matches:
            return matches

        results = list(job.results) if job.results else []
        if not results and job.result is not None:
            results = [job.result]
        return [
            match
            for result in results
            for match in result.tournament_matches or []
        ]

    @staticmethod
    def _job_judge_position_bias(job: RunJob) -> bool | None:
        if job.status != RunStatus.COMPLETED:
            return None
        matches = RunJobManager._collect_tournament_matches_for_bias(job)
        if not matches:
            return None
        return has_judge_position_bias_in_matches(matches)

    @staticmethod
    def _resolve_job_input_mode(job: RunJob) -> InputMode:
        for result in reversed(job.results or []):
            if result.input_mode != InputMode.GENERATION:
                return result.input_mode
            if result.blind_reconstruction_score is not None:
                return InputMode.RECONSTRUCTION
        if job.result:
            if job.result.input_mode != InputMode.GENERATION:
                return job.result.input_mode
            if job.result.blind_reconstruction_score is not None:
                return InputMode.RECONSTRUCTION
        for event in job.events or []:
            if event.event_type != "run_started":
                continue
            raw = event.payload.get("input_mode")
            if raw:
                return normalize_input_mode(str(raw))
        return job.input_mode

    @staticmethod
    def _resolve_job_reconstruction_mode(job: RunJob) -> ReconstructionMode:
        if normalize_reconstruction_mode(job.reconstruction_mode) == ReconstructionMode.MULTI_AGENT:
            return ReconstructionMode.MULTI_AGENT
        for result in reversed(job.results or []):
            if normalize_reconstruction_mode(getattr(result, "reconstruction_mode", None)) == (
                ReconstructionMode.MULTI_AGENT
            ):
                return ReconstructionMode.MULTI_AGENT
        if job.result and normalize_reconstruction_mode(
            getattr(job.result, "reconstruction_mode", None)
        ) == ReconstructionMode.MULTI_AGENT:
            return ReconstructionMode.MULTI_AGENT
        for event in job.events or []:
            if event.event_type != "run_started":
                continue
            raw = event.payload.get("reconstruction_mode")
            if raw is not None:
                return normalize_reconstruction_mode(raw)
        return normalize_reconstruction_mode(job.reconstruction_mode)

    @staticmethod
    def _resolve_job_evaluation_mode(job: RunJob) -> EvaluationMode:
        if job.evaluation_mode in {EvaluationMode.HINDSIGHT, EvaluationMode.X}:
            return job.evaluation_mode
        for result in reversed(job.results or []):
            mode = getattr(result, "evaluation_mode", None)
            if mode in {EvaluationMode.HINDSIGHT, EvaluationMode.X}:
                return mode
        if job.result is not None:
            mode = getattr(job.result, "evaluation_mode", None)
            if mode in {EvaluationMode.HINDSIGHT, EvaluationMode.X}:
                return mode
        for event in job.events or []:
            if event.event_type != "run_started":
                continue
            raw = str(event.payload.get("evaluation_mode") or "").strip().lower()
            if raw == EvaluationMode.HINDSIGHT.value:
                return EvaluationMode.HINDSIGHT
            if raw == EvaluationMode.X.value:
                return EvaluationMode.X
        return EvaluationMode.DEFAULT

    def _resolve_job_research_field(self, job: RunJob) -> str | None:
        titles = _canonical_seed_paper_titles_for_job(job) or _collect_seed_paper_titles(job)
        run_dir: Path | None = None
        try:
            settings = get_settings()
            run_dir = self._run_dir(job.run_id, settings)
        except Exception:
            run_dir = None

        csv_name = job.seed_csv_filename
        if not csv_name and job.source_run_id:
            with self._lock:
                source = self._jobs.get(job.source_run_id)
            if source is not None:
                csv_name = source.seed_csv_filename
                if not titles:
                    titles = (
                        _canonical_seed_paper_titles_for_job(source)
                        or _collect_seed_paper_titles(source)
                    )
            if not csv_name and run_dir is not None:
                try:
                    source_dir = self._run_dir(job.source_run_id, get_settings())
                except Exception:
                    source_dir = None
                if source_dir is not None:
                    label = resolve_research_field(run_dir=source_dir)
                    if label:
                        return label

        return resolve_research_field(
            seed_csv_filename=csv_name,
            run_dir=run_dir,
            titles=titles,
            seed_query=job.seed_paper,
        )

    def _job_to_summary(
        self,
        job: RunJob,
        *,
        continuable: bool = False,
        retryable_failed_seeds: list[FailedSeedInfo] | None = None,
    ) -> RunSummary:
        papers = _canonical_seed_papers_for_job(job)
        input_mode = self._resolve_job_input_mode(job)
        reconstruction_mode = self._resolve_job_reconstruction_mode(job)
        evaluation_mode = self._resolve_job_evaluation_mode(job)
        # Prefer on-disk category when present (covers older payloads missing modes).
        try:
            category = infer_category(get_settings().log_output_dir, job.run_id)
        except Exception:
            category = None
        if category == "reconstruction/multi_agent":
            input_mode = InputMode.RECONSTRUCTION
            reconstruction_mode = ReconstructionMode.MULTI_AGENT
        elif category == "reconstruction/default":
            input_mode = InputMode.RECONSTRUCTION
            reconstruction_mode = ReconstructionMode.DEFAULT
        elif category == "generation/hindsight":
            input_mode = InputMode.GENERATION
            evaluation_mode = EvaluationMode.HINDSIGHT
        elif category == "generation/x":
            input_mode = InputMode.GENERATION
            evaluation_mode = EvaluationMode.X
        elif category == "generation/default":
            input_mode = InputMode.GENERATION
            evaluation_mode = EvaluationMode.DEFAULT
        return RunSummary(
            run_id=job.run_id,
            seed_paper=job.seed_paper,
            seed_papers=papers,
            seed_paper_id=job.seed_paper_id,
            seed_paper_title=job.seed_paper_title,
            seed_paper_titles=_canonical_seed_paper_titles_for_job(job) or _collect_seed_paper_titles(job),
            status=job.status,
            progress_message=job.progress_message,
            created_at=job.created_at,
            updated_at=job.updated_at,
            completed_at=job.completed_at,
            paper_count=len(papers) if papers else 1,
            continuable=continuable,
            retryable_failed_seeds=list(retryable_failed_seeds or []),
            judge_position_bias=self._job_judge_position_bias(job),
            input_mode=input_mode,
            reconstruction_mode=reconstruction_mode,
            evaluation_mode=evaluation_mode,
            research_field=self._resolve_job_research_field(job),
        )

    def _events_for_checkpoint(self, run_id: str, job: RunJob) -> list[RunEvent]:
        if job.events:
            return self._filter_stream_events(list(job.events))
        self._hydrate_job_events_from_disk(run_id)
        with self._lock:
            hydrated = self._jobs.get(run_id)
            if hydrated and hydrated.events:
                return self._filter_stream_events(list(hydrated.events))
        return self._load_full_events(run_id)

    def _retryable_failed_seeds(
        self,
        job: RunJob,
        settings: Settings,
    ) -> list[FailedSeedInfo]:
        if not is_reconstruction_mode(self._resolve_job_input_mode(job)):
            return []
        if job.status not in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}:
            return []
        events = self._events_for_checkpoint(job.run_id, job)
        results = list(job.results) or ([job.result] if job.result is not None else [])
        failed = reconcile_failed_seeds_from_events(
            events,
            completed_result_count=len(results),
        )
        return [
            FailedSeedInfo(
                paper_index=int(item.get("paper_index") or 0),
                seed_paper_ref=str(item.get("seed_paper_ref") or ""),
                error=str(item.get("error") or ""),
            )
            for item in failed
            if str(item.get("seed_paper_ref") or "").strip()
        ]

    def _interrupted_append_checkpoint(
        self,
        job: RunJob,
        settings: Settings,
    ) -> RunCheckpoint | None:
        if not is_reconstruction_mode(self._resolve_job_input_mode(job)):
            return None
        run_dir = self._run_dir(job.run_id, settings)
        checkpoint = load_checkpoint(run_dir)
        if (
            checkpoint is not None
            and checkpoint.benchmark_remaining_seeds
            and checkpoint.benchmark_completed_results
        ):
            return checkpoint
        events = self._events_for_checkpoint(job.run_id, job)
        results = list(job.results) or ([job.result] if job.result is not None else [])
        if not results:
            return None
        return build_interrupted_append_checkpoint_from_events(
            job.run_id,
            events=events,
            completed_results=results,
        )

    def _compute_continuable(self, job: RunJob, settings: Settings) -> bool:
        if is_reconstruction_mode(self._resolve_job_input_mode(job)):
            run_dir = self._run_dir(job.run_id, settings)
            disk_ckpt = load_checkpoint(run_dir)
            from ai_professor.pipeline.derive_multi_agent import load_frozen_refs_bundle

            frozen = load_frozen_refs_bundle(run_dir)
            ma_disk_resume = (
                disk_ckpt is not None
                and bool(disk_ckpt.benchmark_remaining_seeds)
                and (
                    normalize_reconstruction_mode(disk_ckpt.reconstruction_mode)
                    == ReconstructionMode.MULTI_AGENT
                    or frozen is not None
                )
            )
            if ma_disk_resume and job.status in {
                RunStatus.COMPLETED,
                RunStatus.FAILED,
                RunStatus.CANCELLED,
            }:
                return can_resume(disk_ckpt)
            if job.status == RunStatus.COMPLETED:
                return bool(self._retryable_failed_seeds(job, settings)) or (
                    self._interrupted_append_checkpoint(job, settings) is not None
                )
            if job.status not in {RunStatus.FAILED, RunStatus.CANCELLED}:
                return False
            if job.result is not None or job.results:
                return False
            checkpoint = self._resolve_checkpoint(job.run_id, job, settings)
            return can_resume(checkpoint)
        if job.status not in {RunStatus.FAILED, RunStatus.CANCELLED}:
            return False
        if len(job.results or []) > 1:
            return False
        if job.result is not None or job.results:
            return False
        checkpoint = self._resolve_checkpoint(job.run_id, job, settings)
        return can_resume(checkpoint)

    @staticmethod
    def _judge_model_ids_from_events(events: list[RunEvent]) -> list[str]:
        started = next((event for event in events if event.event_type == "run_started"), None)
        if started is None:
            return []
        return [
            str(item).strip()
            for item in (started.payload.get("judge_model_ids") or [])
            if str(item).strip()
        ]

    @staticmethod
    def _filter_stream_events(events: list[RunEvent]) -> list[RunEvent]:
        return [event for event in events if not event.event_type.startswith("llm_")]

    @staticmethod
    def _slim_events_for_api(events: list[RunEvent]) -> list[RunEvent]:
        slimmed: list[RunEvent] = []
        for event in events:
            if event.event_type != "session_completed":
                slimmed.append(event)
                continue
            payload = dict(event.payload)
            rounds = payload.pop("rounds", None) or []
            payload["rounds_count"] = len(rounds)
            payload.pop("initial_idea", None)
            final_idea = payload.get("final_idea")
            if isinstance(final_idea, dict):
                payload["final_idea"] = {
                    "title": final_idea.get("title") or "",
                    "summary": final_idea.get("summary") or "",
                    "problem_gap": "",
                    "proposed_approach": "",
                    "expected_contribution": "",
                    "revision": final_idea.get("revision", 0),
                }
            slimmed.append(
                RunEvent(
                    timestamp=event.timestamp,
                    event_type=event.event_type,
                    payload=payload,
                )
            )
        return slimmed

    def _load_full_events(self, run_id: str) -> list[RunEvent]:
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return []
            if job.events:
                return self._filter_stream_events(list(job.events))
        self._hydrate_job_events_from_disk(run_id)
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return []
            if job.events:
                return self._filter_stream_events(list(job.events))

        try:
            runs_dir = RunJobManager._run_dir(run_id)
        except Exception:
            runs_dir = RunJobManager._run_dir(run_id)
        if not runs_dir.is_dir():
            return []

        events: list[RunEvent] = []
        for audit_path in sorted(runs_dir.glob("**/audit.jsonl")):
            events.extend(self._parse_audit_events(audit_path))
        return self._filter_stream_events(events)

    def get_session_rounds(self, run_id: str, session_id: str) -> list[dict[str, Any]] | None:
        with self._lock:
            job = self._jobs.get(run_id)
        if job is None:
            return None

        for result in job.results:
            for session in result.sessions:
                if session.session_id == session_id:
                    return slim_session_rounds_for_api(
                        [record.model_dump(mode="json") for record in session.rounds]
                    )

        if job.result is not None:
            for session in job.result.sessions:
                if session.session_id == session_id:
                    return slim_session_rounds_for_api(
                        [record.model_dump(mode="json") for record in session.rounds]
                    )

        for event in self._load_full_events(run_id):
            if event.event_type != "session_completed":
                continue
            payload = resolve_spilled_payload(event.payload)
            if payload.get("session_id") == session_id:
                rounds = payload.get("rounds") or []
                return slim_session_rounds_for_api(list(rounds))

        return None

    def _ensure_seed_paper_titles(self, job: RunJob) -> None:
        _sync_job_seed_metadata(job)
        papers = job.seed_papers or ([job.seed_paper] if job.seed_paper else [])
        if len(papers) <= 1:
            return
        titles = _seed_paper_titles_for(
            papers,
            existing=job.seed_paper_titles or None,
            resolve_missing=False,
        )
        if not titles or len(titles) != len(papers):
            return
        job.seed_paper_titles = titles
        with self._lock:
            stored = self._jobs.get(job.run_id)
            if stored is not None:
                stored.seed_paper_titles = titles

    def _hydrate_seed_csv_metadata(self, job: RunJob, *, settings: Settings | None = None) -> None:
        """Fill missing CSV fields from events, checkpoint, or run_dir/seed_csv."""
        if job.seed_csv_id and job.seed_csv_filename:
            return
        if not job.seed_csv_id or not job.seed_csv_filename:
            csv_id, csv_name = self._seed_csv_from_events(job.events)
            job.seed_csv_id = job.seed_csv_id or csv_id
            job.seed_csv_filename = job.seed_csv_filename or csv_name
        try:
            settings = settings or get_settings()
            run_dir = self._run_dir(job.run_id, settings)
        except Exception:
            return
        if not job.seed_csv_id or not job.seed_csv_filename:
            checkpoint = load_checkpoint(run_dir)
            if checkpoint is not None:
                job.seed_csv_id = job.seed_csv_id or checkpoint.seed_csv_id
                job.seed_csv_filename = job.seed_csv_filename or checkpoint.seed_csv_filename
        disk_id, disk_name = resolve_run_csv_meta(run_dir)
        job.seed_csv_id = job.seed_csv_id or disk_id
        job.seed_csv_filename = job.seed_csv_filename or disk_name
        with self._lock:
            stored = self._jobs.get(job.run_id)
            if stored is not None:
                stored.seed_csv_id = stored.seed_csv_id or job.seed_csv_id
                stored.seed_csv_filename = stored.seed_csv_filename or job.seed_csv_filename

    def get_job(self, run_id: str, *, include_events: bool = True) -> RunJob | None:
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return None
            needs_events = include_events and not job.events
        if needs_events:
            self._hydrate_job_events_from_disk(run_id)
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return None
        self._ensure_seed_paper_titles(job)
        try:
            settings = get_settings()
        except Exception:
            settings = None
        self._hydrate_seed_csv_metadata(job, settings=settings)
        try:
            continuable = (
                self._compute_continuable(job, settings) if settings is not None else False
            )
            retryable_failed_seeds = (
                self._retryable_failed_seeds(job, settings) if settings is not None else []
            )
        except Exception:
            continuable = False
            retryable_failed_seeds = []
        if not include_events:
            events: list[RunEvent] = []
        else:
            filtered = self._filter_stream_events(list(job.events))
            events = self._slim_events_for_api(filtered)
        api_job = build_api_run_job(
            job,
            events=events,
            continuable=continuable,
            retryable_failed_seeds=retryable_failed_seeds,
            judge_position_bias=self._job_judge_position_bias(job),
            input_mode=self._resolve_job_input_mode(job),
        )
        return self._apply_live_status_to_job(api_job, settings=settings)

    def get_job_for_stream(self, run_id: str) -> RunJob | None:
        """Job snapshot for SSE: includes llm stream events omitted from get_job()."""
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return None
            needs_events = not job.events
        if needs_events:
            self._hydrate_job_events_from_disk(run_id)
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return None
        try:
            settings = get_settings()
        except Exception:
            settings = None
        self._hydrate_seed_csv_metadata(job, settings=settings)
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return None
            copy = job.model_copy(deep=True)
        copy.events = self._slim_events_for_api(list(copy.events))
        return self._apply_live_status_to_job(copy, settings=settings)

    def get_stream_delta(self, run_id: str, after_index: int) -> RunStreamDelta | None:
        """Incremental SSE snapshot: only the events appended after ``after_index``.

        Deep-copies just the new event slice (not the whole job), so serving a
        long-running SSE stream stays O(new events) instead of O(total events)
        per poll and never blocks on copying large ``PipelineResult`` payloads.
        """
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return None
            needs_events = not job.events
        if needs_events:
            self._hydrate_job_events_from_disk(run_id)
        try:
            settings = get_settings()
        except Exception:
            settings = None
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return None
            total = len(job.events)
            if 0 <= after_index < total:
                new_slice = self._slim_events_for_api(job.events[after_index:])
                new_events = [event.model_copy(deep=True) for event in new_slice]
            else:
                new_events = []
            status = job.status
            progress_message = job.progress_message
            error = job.error
            has_result = job.result is not None
            duration_seconds = job.duration_seconds
        live = self._read_live_status(run_id, settings=settings)
        if live is not None:
            status = RunStatus.RUNNING
            progress = str(live.get("progress_message") or "").strip()
            if progress:
                progress_message = progress
            error = None
        return RunStreamDelta(
            events=new_events,
            total_events=total,
            status=status,
            progress_message=progress_message,
            error=error,
            has_result=has_result,
            duration_seconds=duration_seconds,
        )

    def start_run(
        self,
        seed_papers: str | list[str],
        *,
        models: list[str] | None = None,
        settings: Settings | None = None,
        user_prompt: str | None = None,
        evaluation_mode: EvaluationMode = EvaluationMode.DEFAULT,
        cutoff_date: str | None = None,
        hindsight_ground_truth_days: int | None = None,
        input_mode: InputMode = InputMode.GENERATION,
        reconstruction_mode: ReconstructionMode = ReconstructionMode.DEFAULT,
        judge_model_ids: list[str] | None = None,
        composer_seed_count: int | None = None,
        seed_paper_titles: list[str] | None = None,
        seed_csv_id: str | None = None,
        seed_csv_filename: str | None = None,
        per_model_budget_usd: float | None = None,
    ) -> RunJob:
        settings = settings or get_settings()
        model_ids = models or settings.default_model_ids
        reconstruction_mode = normalize_reconstruction_mode(reconstruction_mode)
        if not is_reconstruction_mode(input_mode):
            reconstruction_mode = ReconstructionMode.DEFAULT
        if len(model_ids) < min_participants_for_input_mode(
            input_mode,
            reconstruction_mode=reconstruction_mode,
        ):
            required = min_participants_for_input_mode(
                input_mode,
                reconstruction_mode=reconstruction_mode,
            )
            raise ValueError(f"At least {required} model(s) are required")

        if isinstance(seed_papers, str):
            papers = [seed_papers.strip()]
        else:
            papers = [paper.strip() for paper in seed_papers if paper.strip()]
        if not papers:
            raise ValueError("At least one seed paper is required")
        if is_reconstruction_mode(input_mode):
            papers = dedupe_seed_ref_list(papers)
            if not papers:
                raise ValueError("At least one seed paper is required")

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{uuid4().hex[:6]}"
        category = category_for_run(
            input_mode=input_mode,
            evaluation_mode=evaluation_mode,
            reconstruction_mode=reconstruction_mode,
        )
        cleaned_titles = [title.strip() for title in (seed_paper_titles or []) if title and title.strip()]
        if len(cleaned_titles) == len(papers):
            resolved_titles = cleaned_titles
        elif is_reconstruction_mode(input_mode):
            # Titles (and precheck) run inside the job worker so POST /api/runs
            # returns a run_id immediately and progress can resume after disconnect.
            resolved_titles = list(papers)
        else:
            resolved_titles = _resolve_display_titles(papers, settings)
        cleaned_csv_id = (seed_csv_id or "").strip() or None
        cleaned_csv_filename = Path(seed_csv_filename or "").name.strip() or None
        # Always allocate the categorized run dir up front so later resolve finds it.
        run_dir = allocate_run_dir(settings.log_output_dir, run_id, category=category)
        if cleaned_csv_id:
            copied = copy_csv_into_run_dir(cleaned_csv_id, run_dir, settings=settings)
            if copied is not None:
                cleaned_csv_filename = copied[1]
        job = RunJob(
            run_id=run_id,
            seed_paper=papers[0],
            seed_papers=papers,
            input_mode=input_mode,
            reconstruction_mode=reconstruction_mode,
            user_prompt=user_prompt,
            seed_paper_titles=resolved_titles,
            seed_paper_title=resolved_titles[0] if len(resolved_titles) == 1 else None,
            seed_csv_id=cleaned_csv_id,
            seed_csv_filename=cleaned_csv_filename,
            selected_models=model_ids,
            per_model_budget_usd=(
                float(per_model_budget_usd)
                if per_model_budget_usd is not None
                else float(settings.default_per_model_budget_usd)
            ),
            model_spend=None,
            evaluation_mode=evaluation_mode,
            cutoff_date=cutoff_date,
            hindsight_ground_truth_days=hindsight_ground_truth_days,
        )
        with self._lock:
            self._jobs[run_id] = job
            self._subscribers.setdefault(run_id, [])

        thread = threading.Thread(
            target=self._execute_run,
            args=(run_id, papers, model_ids, settings),
            kwargs={
                "user_prompt": user_prompt,
                "evaluation_mode": evaluation_mode,
                "cutoff_date": cutoff_date,
                "hindsight_ground_truth_days": hindsight_ground_truth_days,
                "input_mode": input_mode,
                "reconstruction_mode": reconstruction_mode,
                "judge_model_ids": judge_model_ids,
                "composer_seed_count": composer_seed_count,
            },
            daemon=True,
            name=f"run-{run_id}",
        )
        thread.start()
        return job.model_copy(deep=True)

    def derive_multi_agent_from_run(
        self,
        source_run_id: str,
        *,
        models: list[str] | None = None,
        judge_model_ids: list[str] | None = None,
        settings: Settings | None = None,
    ) -> RunJob:
        """Create a new Multi-agent run that freezes refs from a completed Default run."""
        from ai_professor.pipeline.derive_multi_agent import (
            collect_frozen_seeds_from_default_run,
            save_frozen_refs_bundle,
        )

        settings = settings or get_settings()
        with self._lock:
            source = self._jobs.get(source_run_id)
            source_copy = source.model_copy(deep=True) if source is not None else None
        if source_copy is None:
            # Attempt disk load if not in memory.
            self.load_historical_runs(settings.log_output_dir)
            with self._lock:
                source = self._jobs.get(source_run_id)
                source_copy = source.model_copy(deep=True) if source is not None else None
        if source_copy is None:
            raise LookupError(source_run_id)
        source = source_copy
        # Prefer full on-disk results when API-slimmed in-memory results lack refs.
        results = list(source.results or ([source.result] if source.result else []))
        if results and all(item.reference_context is None for item in results):
            summary_path = self._run_dir(source_run_id, settings) / "job_summary.json"
            if summary_path.is_file():
                try:
                    payload = json.loads(summary_path.read_text(encoding="utf-8"))
                    disk_results = [
                        PipelineResult.model_validate(item)
                        for item in (payload.get("results") or [])
                    ]
                    if disk_results:
                        results = disk_results
                        source.results = disk_results
                        source.result = disk_results[0] if len(disk_results) == 1 else None
                except (json.JSONDecodeError, ValueError):
                    pass
        if source.status in {RunStatus.RUNNING, RunStatus.QUEUED}:
            raise RuntimeError("Source run is still in progress")
        if source.status not in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}:
            raise ValueError("Source run must be finished before deriving Multi-agent")
        if not is_reconstruction_mode(self._resolve_job_input_mode(source)):
            raise ValueError("Source run must be a reconstruction benchmark")

        if not results:
            raise ValueError("Source run has no completed paper results")

        source_mode = normalize_reconstruction_mode(source.reconstruction_mode)
        result_modes = {
            normalize_reconstruction_mode(result.reconstruction_mode)
            for result in results
        }
        if ReconstructionMode.MULTI_AGENT in result_modes or source_mode == ReconstructionMode.MULTI_AGENT:
            raise ValueError(
                "Source run must be Default reconstruction "
                f"(found multi-agent)"
            )

        run_dir_source = self._run_dir(source_run_id, settings)
        audit_paths = self._audit_paths_for_run_dir(run_dir_source)
        top_audit = run_dir_source / "audit.jsonl"
        if top_audit.is_file() and top_audit not in audit_paths:
            audit_paths = [top_audit, *audit_paths]

        # Ensure events exist for judge-id recovery without going through API slimming.
        if not source.events:
            self._attach_audit_events(source, run_dir_source)

        bundle = collect_frozen_seeds_from_default_run(
            results,
            source_run_id=source_run_id,
            audit_paths=audit_paths,
        )

        required = min_participants_for_input_mode(
            InputMode.RECONSTRUCTION,
            reconstruction_mode=ReconstructionMode.MULTI_AGENT,
        )
        model_ids = [
            normalize_model_id(item)
            for item in (models or source.selected_models or settings.default_model_ids)
            if normalize_model_id(item)
        ]
        if len(model_ids) < required:
            model_ids = [
                normalize_model_id(item)
                for item in settings.default_model_ids
                if normalize_model_id(item)
            ]
        if len(model_ids) < required:
            raise ValueError(f"At least {required} model(s) are required for Multi-agent")

        resolved_judges = [
            normalize_model_id(item)
            for item in (judge_model_ids or [])
            if normalize_model_id(item)
        ]
        # Multi-agent uses the same model pool for idea + judge (COI recusal later).
        if not resolved_judges:
            resolved_judges = list(model_ids)
        if not resolved_judges:
            events = list(source.events or [])
            if not events:
                for path in audit_paths:
                    events.extend(self._parse_audit_events(path))
            resolved_judges = [
                normalize_model_id(item)
                for item in self._judge_model_ids_from_events(events)
                if normalize_model_id(item)
            ]
        if not resolved_judges:
            resolved_judges = list(settings.default_model_ids) or [
                normalize_model_id(settings.reconstruction_judge_model)
            ]

        papers = bundle.seed_refs_in_order()
        titles = bundle.titles_in_order()
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{uuid4().hex[:6]}"
        category = category_for_run(
            input_mode=InputMode.RECONSTRUCTION,
            evaluation_mode=EvaluationMode.DEFAULT,
            reconstruction_mode=ReconstructionMode.MULTI_AGENT,
        )
        run_dir = allocate_run_dir(settings.log_output_dir, run_id, category=category)
        save_frozen_refs_bundle(run_dir, bundle)

        job = RunJob(
            run_id=run_id,
            seed_paper=papers[0],
            seed_papers=papers,
            input_mode=InputMode.RECONSTRUCTION,
            reconstruction_mode=ReconstructionMode.MULTI_AGENT,
            source_run_id=source_run_id,
            seed_paper_titles=titles,
            seed_paper_title=titles[0] if len(titles) == 1 else None,
            selected_models=model_ids,
            evaluation_mode=EvaluationMode.DEFAULT,
            progress_message=f"Derived from {source_run_id} (frozen refs)",
        )
        with self._lock:
            self._jobs[run_id] = job
            self._subscribers.setdefault(run_id, [])

        thread = threading.Thread(
            target=self._execute_run,
            args=(run_id, papers, model_ids, settings),
            kwargs={
                "input_mode": InputMode.RECONSTRUCTION,
                "reconstruction_mode": ReconstructionMode.MULTI_AGENT,
                "judge_model_ids": resolved_judges,
            },
            daemon=True,
            name=f"run-{run_id}-derive-multi-agent",
        )
        thread.start()
        return job.model_copy(deep=True)

    def continue_run(
        self,
        run_id: str,
        *,
        settings: Settings | None = None,
        seed_overrides: dict[str, str] | None = None,
        seed_refs: list[str] | None = None,
    ) -> RunJob:
        settings = settings or get_settings()
        with self._lock:
            job = self._jobs.get(run_id)
        if job is None:
            raise LookupError(run_id)

        # Prefer an on-disk multi-agent remaining checkpoint over COMPLETED-only
        # paths (failed-seed retry / append continuation). Those paths previously
        # hijacked heal/continue and dropped remaining papers or flipped to default.
        run_dir = self._run_dir(run_id, settings)
        disk_ckpt = load_checkpoint(run_dir)
        from ai_professor.pipeline.derive_multi_agent import load_frozen_refs_bundle

        frozen = load_frozen_refs_bundle(run_dir)
        ma_disk_resume = (
            disk_ckpt is not None
            and bool(disk_ckpt.benchmark_remaining_seeds)
            and (
                normalize_reconstruction_mode(disk_ckpt.reconstruction_mode)
                == ReconstructionMode.MULTI_AGENT
                or frozen is not None
            )
        )

        retry_failed_only = (
            not ma_disk_resume
            and job.status == RunStatus.COMPLETED
            and bool(self._retryable_failed_seeds(job, settings))
        )
        append_continuation = (
            not ma_disk_resume
            and job.status == RunStatus.COMPLETED
            and not retry_failed_only
            and self._interrupted_append_checkpoint(job, settings) is not None
        )
        if ma_disk_resume and job.status == RunStatus.COMPLETED:
            # Treat as cancelled resume so the normal checkpoint path is used.
            with self._lock:
                current = self._jobs.get(run_id)
                if current is not None:
                    current.status = RunStatus.CANCELLED
                    current.completed_at = None
                    current.error = (
                        "Interrupted multi-agent reconstruction; continue to resume"
                    )
                    current.progress_message = (
                        "Interrupted multi-agent run "
                        f"({len(disk_ckpt.benchmark_remaining_seeds)} paper(s) remaining)"
                    )
            job = self._jobs.get(run_id) or job

        if (
            not retry_failed_only
            and not append_continuation
            and job.status not in {RunStatus.FAILED, RunStatus.CANCELLED}
        ):
            raise RuntimeError("Can only continue failed or cancelled runs")

        if retry_failed_only:
            results = list(job.results) or ([job.result] if job.result is not None else [])
            events = self._events_for_checkpoint(run_id, job)
            if seed_refs:
                retryable = {
                    item.seed_paper_ref for item in self._retryable_failed_seeds(job, settings)
                }
                unknown = [ref for ref in seed_refs if ref not in retryable]
                if unknown:
                    raise RuntimeError(
                        "Cannot retry seed paper(s) that are not in the failed list: "
                        + ", ".join(unknown)
                    )
            filtered_overrides = None
            if seed_overrides and seed_refs:
                allowed = set(seed_refs)
                filtered_overrides = {
                    key: value for key, value in seed_overrides.items() if key in allowed
                }
            elif seed_overrides:
                filtered_overrides = seed_overrides
            checkpoint = build_failed_seeds_retry_checkpoint(
                run_id,
                events=events,
                completed_results=results,
                seed_overrides=filtered_overrides,
                seed_refs=seed_refs,
            )
        elif append_continuation:
            results = list(job.results) or ([job.result] if job.result is not None else [])
            checkpoint = self._interrupted_append_checkpoint(job, settings)
            if checkpoint is None:
                raise RuntimeError("No interrupted append progress found to continue from")
        else:
            checkpoint = self._resolve_checkpoint(run_id, job, settings)
            if checkpoint is not None and seed_overrides:
                checkpoint = apply_seed_overrides_to_checkpoint(checkpoint, seed_overrides)

        if not can_resume(checkpoint):
            raise RuntimeError("No saved progress found to continue from")

        failed_path = self._run_dir(run_id, settings) / "failed.json"
        if failed_path.exists():
            failed_path.unlink()

        if retry_failed_only:
            if filtered_overrides and seed_refs and len(seed_refs) == 1:
                replacement = filtered_overrides.get(seed_refs[0], seed_refs[0])
                if replacement != seed_refs[0]:
                    progress_message = f"Retrying with replacement: {replacement}"
                else:
                    progress_message = f"Retrying seed paper: {seed_refs[0]}"
            elif seed_refs and len(seed_refs) == 1:
                progress_message = f"Retrying seed paper: {seed_refs[0]}"
            elif seed_refs:
                progress_message = f"Retrying {len(seed_refs)} failed seed papers"
            else:
                progress_message = "Retrying failed seed papers"
        elif append_continuation and checkpoint is not None:
            progress_message = (
                f"Resuming append ({len(checkpoint.benchmark_remaining_seeds)} paper(s) remaining)"
            )
        else:
            progress_message = "Resuming pipeline"
            if checkpoint is not None and checkpoint.launch_phase in {"precheck", "resolve", "ready"}:
                if checkpoint.launch_phase == "precheck":
                    done = len(checkpoint.launch_precheck_results or [])
                    total = len(checkpoint.launch_all_seeds or [])
                    progress_message = f"Resuming precheck ({done}/{total})"
                elif checkpoint.launch_phase == "resolve":
                    done = len(checkpoint.launch_resolved_titles or [])
                    total = len(checkpoint.launch_ready_seeds or [])
                    progress_message = f"Resuming resolve ({done}/{total})"
                else:
                    progress_message = "Resuming after launch phases"

        with self._lock:
            current = self._jobs.get(run_id)
            if current is None:
                raise LookupError(run_id)
            current.status = RunStatus.QUEUED
            current.error = None
            current.completed_at = None
            current.progress_message = progress_message
            current.updated_at = datetime.now(timezone.utc)
            self._cancel_requested.discard(run_id)

        judge_model_ids = checkpoint.judge_model_ids or self._judge_model_ids_from_events(
            self._events_for_checkpoint(run_id, job)
        )

        # Restore seed / mode metadata lost when a derived run is reloaded mid-flight.
        seed_papers = list(job.seed_papers or ([job.seed_paper] if job.seed_paper else []))
        if not seed_papers and checkpoint.benchmark_remaining_seeds:
            seed_papers = list(checkpoint.benchmark_remaining_seeds)
        if not seed_papers and str(checkpoint.seed_query or "").strip():
            seed_papers = [
                line.strip() for line in checkpoint.seed_query.splitlines() if line.strip()
            ]
        from ai_professor.pipeline.derive_multi_agent import load_frozen_refs_bundle

        frozen = load_frozen_refs_bundle(self._run_dir(run_id, settings))
        if not seed_papers and frozen is not None:
            seed_papers = frozen.seed_refs_in_order()
        reconstruction_mode = normalize_reconstruction_mode(
            checkpoint.reconstruction_mode or job.reconstruction_mode
        )
        # Derived Multi-agent runs always have frozen_refs.json. Never fall back to
        # Default after interrupt/continue (checkpoint/job mode can be lost mid-flight).
        if frozen is not None:
            reconstruction_mode = ReconstructionMode.MULTI_AGENT
        elif job.source_run_id and normalize_reconstruction_mode(
            job.reconstruction_mode
        ) == ReconstructionMode.MULTI_AGENT:
            reconstruction_mode = ReconstructionMode.MULTI_AGENT
        # Persist corrected mode onto the resume checkpoint so downstream code that
        # reads resume.reconstruction_mode cannot silently flip back to DEFAULT.
        if checkpoint is not None:
            checkpoint.reconstruction_mode = reconstruction_mode
        with self._lock:
            current = self._jobs.get(run_id)
            if current is not None:
                if seed_papers and not current.seed_papers:
                    current.seed_papers = seed_papers
                    current.seed_paper = seed_papers[0]
                current.reconstruction_mode = reconstruction_mode
                if checkpoint.source_run_id and not current.source_run_id:
                    current.source_run_id = checkpoint.source_run_id
                if is_reconstruction_mode(checkpoint.input_mode):
                    current.input_mode = InputMode.RECONSTRUCTION

        thread = threading.Thread(
            target=self._execute_run,
            args=(run_id, seed_papers or [job.seed_paper], job.selected_models, settings),
            kwargs={
                "resume": checkpoint,
                "user_prompt": job.user_prompt,
                "input_mode": (
                    InputMode.RECONSTRUCTION
                    if is_reconstruction_mode(checkpoint.input_mode)
                    else self._resolve_job_input_mode(job)
                ),
                "reconstruction_mode": reconstruction_mode,
                "judge_model_ids": judge_model_ids or None,
            },
            daemon=True,
            name=f"run-{run_id}-continue",
        )
        thread.start()
        return self.get_job(run_id) or job

    def append_seed_papers(
        self,
        run_id: str,
        seed_papers: list[str],
        *,
        settings: Settings | None = None,
    ) -> RunJob:
        settings = settings or get_settings()
        cleaned = [paper.strip() for paper in seed_papers if paper and paper.strip()]
        if not cleaned:
            raise ValueError("At least one seed paper is required")

        with self._lock:
            job = self._jobs.get(run_id)
        if job is None:
            raise LookupError(run_id)
        if job.status != RunStatus.COMPLETED:
            raise RuntimeError("Can only append seed papers to completed runs")
        if not is_reconstruction_mode(self._resolve_job_input_mode(job)):
            raise RuntimeError("Append seeds is only supported for reconstruction benchmark runs")
        if self._retryable_failed_seeds(job, settings):
            raise RuntimeError("Retry failed seed papers before appending new ones")

        results = list(job.results) or ([job.result] if job.result is not None else [])
        if not results:
            raise RuntimeError("Run has no benchmark results to extend")

        existing = job.seed_papers or ([job.seed_paper] if job.seed_paper else [])
        events = self._events_for_checkpoint(run_id, job)
        checkpoint = build_append_seeds_checkpoint(
            run_id,
            existing_seed_papers=existing,
            events=events,
            completed_results=results,
            new_seed_papers=cleaned,
        )
        if checkpoint is None:
            raise ValueError("All seed papers are already in this run")
        if not can_resume(checkpoint):
            raise RuntimeError("Could not prepare append checkpoint")

        run_dir = self._run_dir(run_id, settings)
        save_benchmark_checkpoint(run_dir, checkpoint)

        with self._lock:
            current = self._jobs.get(run_id)
            if current is None:
                raise LookupError(run_id)
            current.status = RunStatus.QUEUED
            current.error = None
            current.completed_at = None
            current.progress_message = f"Appending {len(checkpoint.benchmark_remaining_seeds)} seed paper(s)"
            current.updated_at = datetime.now(timezone.utc)
            self._cancel_requested.discard(run_id)

        judge_model_ids = checkpoint.judge_model_ids or self._judge_model_ids_from_events(events)

        from ai_professor.pipeline.derive_multi_agent import load_frozen_refs_bundle

        frozen = load_frozen_refs_bundle(run_dir)
        reconstruction_mode = normalize_reconstruction_mode(
            checkpoint.reconstruction_mode or job.reconstruction_mode
        )
        if frozen is not None:
            reconstruction_mode = ReconstructionMode.MULTI_AGENT
        checkpoint.reconstruction_mode = reconstruction_mode
        with self._lock:
            current = self._jobs.get(run_id)
            if current is not None:
                current.reconstruction_mode = reconstruction_mode

        thread = threading.Thread(
            target=self._execute_run,
            args=(run_id, existing, job.selected_models, settings),
            kwargs={
                "resume": checkpoint,
                "user_prompt": job.user_prompt,
                "input_mode": self._resolve_job_input_mode(job),
                "reconstruction_mode": reconstruction_mode,
                "judge_model_ids": judge_model_ids or None,
            },
            daemon=True,
            name=f"run-{run_id}-append-seeds",
        )
        thread.start()
        return self.get_job(run_id) or job

    def skip_failed_seeds(
        self,
        run_id: str,
        seed_refs: list[str] | None = None,
        *,
        settings: Settings | None = None,
    ) -> RunJob:
        """Permanently discard failed seed papers so the run can append replacements."""
        settings = settings or get_settings()
        with self._lock:
            job = self._jobs.get(run_id)
        if job is None:
            raise LookupError(run_id)
        if job.status != RunStatus.COMPLETED:
            raise RuntimeError("Can only skip failed seeds on completed runs")
        if not is_reconstruction_mode(self._resolve_job_input_mode(job)):
            raise RuntimeError("Skip failed seeds is only supported for reconstruction benchmark runs")

        retryable = self._retryable_failed_seeds(job, settings)
        if not retryable:
            raise RuntimeError("No failed seed papers to skip")

        if seed_refs:
            allowed = {item.seed_paper_ref for item in retryable}
            unknown = [ref for ref in seed_refs if ref not in allowed]
            if unknown:
                raise RuntimeError(
                    "Cannot skip seed paper(s) that are not in the failed list: "
                    + ", ".join(unknown)
                )
            skip_set = set(seed_refs)
            to_skip = [item for item in retryable if item.seed_paper_ref in skip_set]
        else:
            to_skip = list(retryable)

        remaining = [
            item for item in retryable if item.seed_paper_ref not in {s.seed_paper_ref for s in to_skip}
        ]
        results = list(job.results) or ([job.result] if job.result is not None else [])

        run_dir = self._run_dir(run_id, settings)
        run_dir.mkdir(parents=True, exist_ok=True)
        audit_logger = AuditLogger(
            run_id,
            run_dir / "audit.jsonl",
            artifacts_dir=self._artifacts_dir(run_id, settings),
            threshold_bytes=settings.large_output_threshold_bytes,
        )

        for item in to_skip:
            payload = {
                "paper_index": item.paper_index,
                "seed_paper_ref": item.seed_paper_ref,
                "error": item.error,
                "reason": "user_skipped",
            }
            stored = audit_logger.log("seed_paper_skipped", payload)
            self._append_event(run_id, "seed_paper_skipped", stored, settings=settings)

        completed_payload = {
            "total_papers": len(results),
            "failed_seed_count": len(remaining),
            "failed_seeds": [
                {
                    "paper_index": item.paper_index,
                    "seed_paper_ref": item.seed_paper_ref,
                    "error": item.error,
                }
                for item in remaining
            ],
            "skipped_seed_count": len(to_skip),
            "skipped_seeds": [
                {
                    "paper_index": item.paper_index,
                    "seed_paper_ref": item.seed_paper_ref,
                }
                for item in to_skip
            ],
        }
        stored_completed = audit_logger.log("benchmark_completed", completed_payload)
        progress = (
            f"Skipped {len(to_skip)} failed seed paper(s)"
            if not remaining
            else f"Skipped {len(to_skip)} failed seed paper(s); {len(remaining)} still failed"
        )
        self._append_event(
            run_id,
            "benchmark_completed",
            stored_completed,
            progress_message=progress,
            settings=settings,
        )

        # Drop leftover retry checkpoint so resume is not confused.
        checkpoint_path = run_dir / "checkpoint.json"
        if checkpoint_path.exists() and not remaining:
            checkpoint_path.unlink()

        return self.get_job(run_id) or job

    def _resolve_checkpoint(
        self,
        run_id: str,
        job: RunJob,
        settings: Settings,
    ) -> RunCheckpoint | None:
        run_dir = self._run_dir(run_id, settings)
        checkpoint = load_checkpoint(run_dir)
        if checkpoint is not None:
            return checkpoint
        events = self._events_for_checkpoint(run_id, job)
        reconstruction = is_reconstruction_mode(self._resolve_job_input_mode(job))
        if not reconstruction:
            # Fall back to run_started input_mode when job metadata was lost on reload.
            started = next((event for event in events if event.event_type == "run_started"), None)
            if started is not None and is_reconstruction_mode(
                str(started.payload.get("input_mode") or "")
            ):
                reconstruction = True
        if reconstruction:
            benchmark = build_benchmark_checkpoint_from_events(run_id, events)
            if benchmark is not None:
                return benchmark
            # Hydrate seed list from frozen_refs when events alone are incomplete.
            from ai_professor.pipeline.derive_multi_agent import load_frozen_refs_bundle

            frozen = load_frozen_refs_bundle(run_dir)
            seed_papers = list(job.seed_papers or [])
            if not seed_papers and frozen is not None:
                seed_papers = frozen.seed_refs_in_order()
            if not seed_papers:
                started = next(
                    (event for event in events if event.event_type == "run_started"),
                    None,
                )
                if started is not None:
                    seed_papers = [
                        str(item).strip()
                        for item in (started.payload.get("seed_papers") or [])
                        if str(item).strip()
                    ]
            launch = build_launch_checkpoint_from_events(
                run_id,
                events,
                seed_papers=seed_papers or ([job.seed_paper] if job.seed_paper else []),
                model_ids=job.selected_models,
                judge_model_ids=self._judge_model_ids_from_events(events),
                input_mode=InputMode.RECONSTRUCTION,
            )
            if launch is not None:
                return launch
            # Do not fall through to generation-session checkpoints for reconstruction.
            return None
        return build_checkpoint_from_events(run_id, events)

    def can_continue_run(self, run_id: str, *, settings: Settings | None = None) -> bool:
        settings = settings or get_settings()
        with self._lock:
            job = self._jobs.get(run_id)
        if job is None:
            return False
        return self._compute_continuable(job, settings)

    def cancel_run(self, run_id: str) -> RunJob | None:
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return None
            if job.status not in {RunStatus.QUEUED, RunStatus.RUNNING}:
                return job.model_copy(deep=True)
            self._cancel_requested.add(run_id)
            tracker = self._cost_trackers.get(run_id)
            if tracker is not None:
                tracker.close()
        try:
            settings = get_settings()
        except Exception:
            settings = None
        if settings is not None:
            self._append_event(
                run_id,
                "run_stopping",
                {},
                progress_message="Stopping pipeline",
                settings=settings,
            )
        else:
            with self._lock:
                job = self._jobs.get(run_id)
                if job is not None:
                    job.progress_message = "Stopping pipeline"
                    job.updated_at = datetime.now(timezone.utc)
                    subscribers = list(self._subscribers.get(run_id, []))
            for condition in subscribers:
                with condition:
                    condition.notify_all()
        return self.get_job(run_id)

    def append_judge(
        self,
        run_id: str,
        judge_model_ids: list[str],
        *,
        idea_model_ids: list[str] | None = None,
        model_whitelist: list[str] | None = None,
        idea_judge_model_ids: list[str] | None = None,
        settings: Settings | None = None,
    ) -> AppendJudgeResponse:
        settings = settings or get_settings()
        idea_model_ids = list(idea_model_ids or [])
        if not judge_model_ids and not idea_model_ids:
            raise ValueError("At least one judge or idea model is required")
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                raise LookupError(run_id)
            if job.status == RunStatus.RUNNING:
                raise RuntimeError("Run is already in progress")
            if not is_reconstruction_mode(self._resolve_job_input_mode(job)):
                raise ValueError("Append models is only supported for reconstruction benchmark runs")
            results = list(job.results or ([job.result] if job.result else []))
            if not results:
                raise ValueError("Run has no benchmark results to extend")
            if not any(item.benchmark_cases for item in results):
                raise ValueError("Run has no reconstruction benchmark cases")
            existing_idea_ids = set(existing_proposer_model_ids(results))
            duplicate_ideas = [
                mid for mid in idea_model_ids if proposer_fully_applied(results, mid)
            ]
            if duplicate_ideas:
                raise ValueError(
                    f"Idea model already applied: {', '.join(duplicate_ideas)}"
                )
            if model_whitelist is not None:
                available_models = set(existing_idea_ids)
                if results[0].benchmark_summary:
                    available_models.update(results[0].benchmark_summary.judge_model_ids)
                unavailable = [
                    model_id
                    for model_id in model_whitelist
                    if model_id not in available_models
                ]
                if unavailable:
                    raise ValueError(
                        "Whitelisted model(s) are not available in this benchmark: "
                        + ", ".join(unavailable)
                    )
            if idea_model_ids and idea_judge_model_ids is not None:
                available_judges = set(
                    results[0].benchmark_summary.judge_model_ids
                    if results[0].benchmark_summary
                    else []
                )
                available_judges.update(judge_model_ids)
                unavailable = [
                    model_id
                    for model_id in idea_judge_model_ids
                    if model_id not in available_judges
                ]
                if unavailable:
                    raise ValueError(
                        "Idea judge model(s) are not available in this benchmark: "
                        + ", ".join(unavailable)
                    )

        thread = threading.Thread(
            target=self._execute_append_models,
            args=(
                run_id,
                results,
                judge_model_ids,
                idea_model_ids,
                model_whitelist,
                idea_judge_model_ids,
                settings,
            ),
            daemon=True,
            name=f"append-models-{run_id}",
        )
        thread.start()
        return AppendJudgeResponse(
            run_id=run_id,
            status=RunStatus.RUNNING,
            judge_model_id=judge_model_ids[0] if judge_model_ids else None,
            judge_model_ids=judge_model_ids,
            idea_model_ids=idea_model_ids,
            model_whitelist=model_whitelist,
        )

    def _execute_append_models(
        self,
        run_id: str,
        results: list[PipelineResult],
        judge_model_ids: list[str],
        idea_model_ids: list[str],
        model_whitelist: list[str] | None,
        idea_judge_model_ids: list[str] | None,
        settings: Settings,
    ) -> None:
        run_dir = self._run_dir(run_id, settings)
        audit_logger = AuditLogger(
            run_id,
            run_dir / "audit.jsonl",
            artifacts_dir=self._artifacts_dir(run_id, settings),
            threshold_bytes=settings.large_output_threshold_bytes,
        )

        def audit(event_type: str, payload: dict[str, Any]) -> None:
            stored_payload = audit_logger.log(event_type, payload)
            self._append_event(run_id, event_type, stored_payload, settings=settings)

        parts: list[str] = []
        if idea_model_ids:
            parts.append(
                idea_model_ids[0]
                if len(idea_model_ids) == 1
                else f"{len(idea_model_ids)} idea models"
            )
        if judge_model_ids:
            parts.append(
                judge_model_ids[0]
                if len(judge_model_ids) == 1
                else f"{len(judge_model_ids)} judges"
            )
        label = " + ".join(parts) if parts else "models"
        self._update_job(
            run_id,
            status=RunStatus.RUNNING,
            progress_message=f"Appending {label}",
            error=None,
        )
        judged_count = 0
        idea_count = 0
        current_results = results
        initial_summary = results[0].benchmark_summary if results else None
        baseline_judge_ids = list(initial_summary.judge_model_ids) if initial_summary else []
        try:
            with OpenRouterClient(settings) as llm:
                for judge_model_id in judge_model_ids:
                    summary = current_results[0].benchmark_summary if current_results else None
                    existing_judge_ids = list(summary.judge_model_ids) if summary else []
                    if judge_model_id in existing_judge_ids:
                        logger.info(
                            "Skipping already-applied judge %s for run %s",
                            judge_model_id,
                            run_id,
                        )
                        continue
                    current_results, count = append_judge_to_results(
                        current_results,
                        judge_model_id=judge_model_id,
                        llm=llm,
                        proposer_model_ids=model_whitelist,
                        audit=audit,
                    )
                    judged_count += count

                summary = current_results[0].benchmark_summary if current_results else None
                all_judge_ids = list(summary.judge_model_ids) if summary else list(baseline_judge_ids)
                for added in judge_model_ids:
                    if added not in all_judge_ids:
                        all_judge_ids.append(added)
                judges_for_new_ideas = (
                    list(idea_judge_model_ids)
                    if idea_judge_model_ids is not None
                    else (
                        list(model_whitelist)
                        if model_whitelist is not None
                        else all_judge_ids
                    )
                )
                if idea_model_ids and not judges_for_new_ideas:
                    raise ValueError("Cannot append idea models without at least one judge model")

                if idea_model_ids:
                    current_results = hydrate_results_with_audit_references(
                        current_results,
                        run_dir / "audit.jsonl",
                    )

                for idea_model_id in idea_model_ids:
                    current_results, count = append_proposer_to_results(
                        current_results,
                        proposer_model_id=idea_model_id,
                        llm=llm,
                        judge_model_ids=judges_for_new_ideas,
                        summary_judge_model_ids=all_judge_ids,
                        settings=settings,
                        audit=audit,
                    )
                    idea_count += count

            benchmark_summary = current_results[0].benchmark_summary
            selected_models = existing_proposer_model_ids(current_results)
            if idea_count and judged_count:
                done_message = "Models appended"
            elif idea_count:
                done_message = "Idea model appended" if len(idea_model_ids) == 1 else "Idea models appended"
            else:
                done_message = "Judge appended" if len(judge_model_ids) == 1 else "Judges appended"
            update_fields: dict[str, Any] = {
                "status": RunStatus.COMPLETED,
                "progress_message": done_message,
                "results": current_results,
                "result": current_results[0] if len(current_results) == 1 else None,
                "error": None,
            }
            if selected_models:
                update_fields["selected_models"] = selected_models
            self._update_job(run_id, **update_fields)
            if benchmark_summary is not None:
                self._persist_benchmark_results(
                    run_id,
                    settings,
                    results=current_results,
                    benchmark_summary=benchmark_summary,
                )
        except Exception as exc:
            logger.exception("Append models failed for run %s", run_id)
            # Keep any in-progress mutations (e.g. judges finished, some idea papers done).
            selected_models = existing_proposer_model_ids(current_results)
            update_fields = {
                "status": RunStatus.COMPLETED,
                "progress_message": "Append models failed",
                "error": str(exc),
                "results": current_results,
                "result": current_results[0] if len(current_results) == 1 else None,
            }
            if selected_models:
                update_fields["selected_models"] = selected_models
            self._update_job(run_id, **update_fields)
            benchmark_summary = (
                current_results[0].benchmark_summary if current_results else None
            )
            if benchmark_summary is not None and (judged_count or idea_count or selected_models):
                try:
                    self._persist_benchmark_results(
                        run_id,
                        settings,
                        results=current_results,
                        benchmark_summary=benchmark_summary,
                    )
                except Exception:
                    logger.exception(
                        "Failed to persist partial append results for run %s", run_id
                    )
            audit(
                "append_models_failed",
                {
                    "error": str(exc),
                    "judge_model_ids": judge_model_ids,
                    "idea_model_ids": idea_model_ids,
                    "judged_count": judged_count,
                    "idea_count": idea_count,
                },
            )
    def _persist_benchmark_results(
        self,
        run_id: str,
        settings: Settings,
        *,
        results: list[PipelineResult],
        benchmark_summary: ReconstructionBenchmarkSummary,
    ) -> None:
        run_dir = self._run_dir(run_id, settings)
        run_dir.mkdir(parents=True, exist_ok=True)
        seed_papers = [item.seed_query for item in results if item.seed_query]
        with self._lock:
            job = self._jobs.get(run_id)
        payload = {
            "run_id": run_id,
            "seed_papers": seed_papers,
            "seed_csv_id": job.seed_csv_id if job else None,
            "seed_csv_filename": job.seed_csv_filename if job else None,
            "reconstruction_mode": (
                (job.reconstruction_mode if job else ReconstructionMode.DEFAULT).value
            ),
            "source_run_id": job.source_run_id if job else None,
            "benchmark_summary": benchmark_summary.model_dump(mode="json"),
            "results": [item.model_dump(mode="json") for item in results],
        }
        summary_path = run_dir / "job_summary.json"
        summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if results:
            (run_dir / "summary.json").write_text(
                json.dumps(results[0].model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def _is_cancel_requested(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._cancel_requested

    def get_cost_tracker(self, run_id: str) -> CostTracker | None:
        with self._lock:
            return self._cost_trackers.get(run_id)

    def approve_budget(
        self,
        run_id: str,
        *,
        model_id: str | None = None,
        raise_budget_by_usd: float | None = None,
        set_budget_usd: float | None = None,
    ) -> RunJob | None:
        tracker = self.get_cost_tracker(run_id)
        if tracker is None:
            with self._lock:
                job = self._jobs.get(run_id)
            return job
        snap = tracker.approve(
            model_id=model_id,
            raise_budget_by_usd=raise_budget_by_usd,
            set_budget_usd=set_budget_usd,
        )
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return None
            job.model_spend = snap
            if job.status == RunStatus.WAITING_BUDGET:
                job.status = RunStatus.RUNNING
                job.progress_message = "Budget approved; continuing"
                job.updated_at = datetime.now(timezone.utc)
            updated = job.model_copy(deep=True)
        self._persist_model_spend(run_id, snap)
        self._append_event(
            run_id,
            "budget_approved",
            {
                "model_id": model_id or snap.get("waiting_model_id"),
                "raise_budget_by_usd": raise_budget_by_usd,
                "set_budget_usd": set_budget_usd,
                "spend": snap,
            },
            progress_message="Budget approved; continuing",
            job_fields={
                "status": RunStatus.RUNNING,
                "model_spend": snap,
                "progress_message": "Budget approved; continuing",
            },
        )
        return updated


    def delete_run(self, run_id: str, *, settings: Settings | None = None) -> None:
        settings = settings or get_settings()
        runs_dir = settings.log_output_dir
        self._ensure_deleted_registry(runs_dir)
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                raise LookupError(run_id)
            if job.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
                raise RuntimeError("Cannot delete a run that is still in progress")
            del self._jobs[run_id]
            self._subscribers.pop(run_id, None)
            self._cancel_requested.discard(run_id)

        self._mark_run_deleted(run_id)
        if self._ui_preferences is not None:
            self._ui_preferences.remove_run_favorite(run_id)
        for path in (
            self._run_dir(run_id, settings),
            self._artifacts_dir(run_id, settings),
        ):
            self._remove_run_dir(path)

    @staticmethod
    def _deleted_runs_file(runs_dir: Path) -> Path:
        return runs_dir / ".deleted_runs.json"

    def _ensure_deleted_registry(self, runs_dir: Path) -> None:
        if self._deleted_runs_path is None:
            self._load_deleted_run_ids(runs_dir)

    def _load_deleted_run_ids(self, runs_dir: Path) -> None:
        path = self._deleted_runs_file(runs_dir)
        self._deleted_runs_path = path
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.warning("Could not read deleted runs registry at %s", path)
            return
        if isinstance(payload, list):
            self._deleted_run_ids = {str(run_id) for run_id in payload}

    def _mark_run_deleted(self, run_id: str) -> None:
        self._deleted_run_ids.add(run_id)
        path = self._deleted_runs_path
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(sorted(self._deleted_run_ids), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _is_deleted(self, run_id: str) -> bool:
        return run_id in self._deleted_run_ids

    def init_ui_preferences(self, runs_dir: Path) -> None:
        if self._ui_preferences is None:
            self._ui_preferences = UiPreferencesStore(runs_dir)

    def get_run_favorites(self) -> list[str]:
        if self._ui_preferences is None:
            return []
        return self._ui_preferences.get_run_favorites()

    def set_run_favorites(self, favorites: list[str]) -> list[str]:
        if self._ui_preferences is None:
            raise RuntimeError("UI preferences store is not initialized")
        return self._ui_preferences.set_run_favorites(favorites)

    @staticmethod
    def _remove_run_dir(path: Path) -> bool:
        if not path.exists():
            return True
        try:
            shutil.rmtree(path)
            return True
        except OSError as exc:
            logger.warning("Failed to remove run directory %s: %s", path, exc)
            return False

    @staticmethod
    def _user_prompt_from_events(events: list[RunEvent]) -> str | None:
        for event in events:
            if event.event_type != "run_started":
                continue
            prompt = str(event.payload.get("user_prompt") or "").strip()
            if prompt:
                return prompt
        return None

    @staticmethod
    def _seed_csv_from_events(events: list[RunEvent]) -> tuple[str | None, str | None]:
        for event_type in ("run_started", "seed_precheck_started"):
            for event in events:
                if event.event_type != event_type:
                    continue
                csv_id = str(event.payload.get("seed_csv_id") or "").strip() or None
                csv_name = str(event.payload.get("seed_csv_filename") or "").strip() or None
                if csv_id or csv_name:
                    return csv_id, csv_name
        for event in events:
            csv_id = str(event.payload.get("seed_csv_id") or "").strip() or None
            csv_name = str(event.payload.get("seed_csv_filename") or "").strip() or None
            if csv_id or csv_name:
                return csv_id, csv_name
        return None, None

    def load_historical_runs(self, runs_dir: Path) -> None:
        if not runs_dir.exists():
            return
        self._load_deleted_run_ids(runs_dir)

        for job_summary_path in sorted(iter_run_marker_files(runs_dir, "job_summary.json"), reverse=True):
            run_id = job_summary_path.parent.name
            if self._is_deleted(run_id):
                continue
            with self._lock:
                if run_id in self._jobs:
                    continue
            try:
                payload = json.loads(job_summary_path.read_text(encoding="utf-8"))
                raw_results = [PipelineResult.model_validate(item) for item in payload.get("results") or []]
                results = refresh_benchmark_results_scores(raw_results)
                seed_papers = _seed_papers_from_payload(
                    seed_papers=payload.get("seed_papers") or [],
                    seed_query=results[0].seed_query if results else None,
                )
            except (json.JSONDecodeError, ValueError):
                continue
            if not results:
                continue
            participants = list(results[0].participants.values()) if results[0].participants else []
            seed_paper_titles = _seed_paper_titles_for(
                seed_papers,
                existing=[item.seed_paper_title for item in results if item.seed_paper_title],
                resolve_missing=False,
            )
            primary = results[0]
            seed_csv_id = str(payload.get("seed_csv_id") or "").strip() or None
            seed_csv_filename = str(payload.get("seed_csv_filename") or "").strip() or None
            # If an on-disk multi-agent checkpoint still has remaining papers, this
            # run is interrupted — do NOT mark COMPLETED (that forces append /
            # failed-seed retry paths and blocks normal multi-agent continue).
            run_dir = job_summary_path.parent
            disk_ckpt = load_checkpoint(run_dir)
            from ai_professor.pipeline.derive_multi_agent import load_frozen_refs_bundle

            frozen = load_frozen_refs_bundle(run_dir)
            status = RunStatus.COMPLETED
            progress_message = "Loaded from disk"
            if (
                disk_ckpt is not None
                and disk_ckpt.benchmark_remaining_seeds
                and (
                    normalize_reconstruction_mode(disk_ckpt.reconstruction_mode)
                    == ReconstructionMode.MULTI_AGENT
                    or frozen is not None
                )
            ):
                status = RunStatus.CANCELLED
                progress_message = (
                    "Interrupted multi-agent run "
                    f"({len(disk_ckpt.benchmark_remaining_seeds)} paper(s) remaining)"
                )
            job = RunJob(
                run_id=run_id,
                seed_paper=seed_papers[0] if seed_papers else results[0].seed_query,
                seed_papers=seed_papers,
                seed_paper_titles=seed_paper_titles,
                seed_paper_title=seed_paper_titles[0] if len(seed_paper_titles) == 1 else None,
                seed_csv_id=seed_csv_id,
                seed_csv_filename=seed_csv_filename,
                user_prompt=str(payload.get("user_prompt") or "").strip() or None,
                selected_models=participants,
                input_mode=primary.input_mode,
                reconstruction_mode=normalize_reconstruction_mode(
                    payload.get("reconstruction_mode") or primary.reconstruction_mode
                ),
                source_run_id=str(payload.get("source_run_id") or "").strip() or None,
                evaluation_mode=primary.evaluation_mode,
                cutoff_date=primary.cutoff_date,
                hindsight_ground_truth_days=primary.hindsight_ground_truth_days,
                status=status,
                progress_message=progress_message,
                result=results[0] if len(results) == 1 else None,
                results=results,
                created_at=results[0].started_at,
                completed_at=None if status != RunStatus.COMPLETED else results[-1].completed_at,
                error=(
                    "Interrupted multi-agent reconstruction; continue to resume"
                    if status == RunStatus.CANCELLED
                    else None
                ),
            )
            self._attach_audit_events(job, job_summary_path.parent)
            self._attach_model_spend(job, job_summary_path.parent)
            if not job.user_prompt:
                job.user_prompt = self._user_prompt_from_events(job.events)
            if not job.seed_csv_id or not job.seed_csv_filename:
                csv_id, csv_name = self._seed_csv_from_events(job.events)
                job.seed_csv_id = job.seed_csv_id or csv_id
                job.seed_csv_filename = job.seed_csv_filename or csv_name
            if not job.seed_csv_filename:
                resolved = resolve_run_csv_file(job_summary_path.parent)
                if resolved is not None:
                    job.seed_csv_filename = resolved[1]
            with self._lock:
                self._jobs[run_id] = job

        for summary_path in sorted(iter_run_marker_files(runs_dir, "summary.json"), reverse=True):
            if (summary_path.parent / "job_summary.json").exists():
                continue
            run_id = summary_path.parent.name
            if self._is_deleted(run_id):
                continue
            with self._lock:
                if run_id in self._jobs:
                    continue
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
                result = PipelineResult.model_validate(payload)
                seed_papers = _seed_papers_from_payload(seed_query=result.seed_query or result.seed_paper_id)
            except (json.JSONDecodeError, ValueError):
                continue
            participants = list(result.participants.values()) if result.participants else []
            seed_paper_titles = _seed_paper_titles_for(
                seed_papers,
                existing=[result.seed_paper_title] if result.seed_paper_title else None,
                resolve_missing=False,
            )
            job = RunJob(
                run_id=run_id,
                seed_paper=seed_papers[0] if seed_papers else (result.seed_query or result.seed_paper_id),
                seed_papers=seed_papers,
                seed_paper_id=result.seed_paper_id,
                seed_paper_title=result.seed_paper_title or None,
                seed_paper_titles=seed_paper_titles,
                selected_models=participants,
                input_mode=result.input_mode,
                evaluation_mode=result.evaluation_mode,
                cutoff_date=result.cutoff_date,
                hindsight_ground_truth_days=result.hindsight_ground_truth_days,
                status=RunStatus.COMPLETED,
                progress_message="Loaded from disk",
                result=result,
                results=[result],
                completed_at=result.completed_at,
            )
            self._attach_audit_events(job, summary_path.parent)
            self._attach_model_spend(job, summary_path.parent)
            if not job.user_prompt:
                job.user_prompt = self._user_prompt_from_events(job.events)
            with self._lock:
                self._jobs[run_id] = job

        for failed_path in sorted(iter_run_marker_files(runs_dir, "failed.json"), reverse=True):
            run_id = failed_path.parent.name
            if self._is_deleted(run_id):
                continue
            with self._lock:
                if run_id in self._jobs:
                    continue
            job = self._load_failed_run(run_id, failed_path)
            if job is not None:
                self._attach_audit_events(job, failed_path.parent)
                self._attach_model_spend(job, failed_path.parent)
                with self._lock:
                    self._jobs[run_id] = job

        for audit_path in sorted(iter_run_marker_files(runs_dir, "audit.jsonl"), reverse=True):
            run_id = audit_path.parent.name
            if self._is_deleted(run_id):
                continue
            run_dir = audit_path.parent
            if (run_dir / "summary.json").exists() or (run_dir / "failed.json").exists():
                continue
            with self._lock:
                if run_id in self._jobs:
                    continue
            job = self._load_incomplete_run_from_audit(audit_path)
            if job is not None:
                self._attach_model_spend(job, run_dir)
                with self._lock:
                    self._jobs[run_id] = job

    def wait_for_event(self, run_id: str, after_index: int, timeout: float = 30.0) -> bool:
        """Block until a new event (past ``after_index``) or a terminal status.

        Returns ``True`` if the run still exists (caller should re-read), or
        ``False`` if it disappeared. Avoids copying the job: callers fetch the
        actual snapshot separately via :meth:`get_stream_delta`.
        """
        condition = threading.Condition()
        with self._lock:
            if run_id not in self._jobs:
                return False
            self._subscribers.setdefault(run_id, []).append(condition)
            job = self._jobs[run_id]
            if len(job.events) > after_index or job.status in {
                RunStatus.COMPLETED,
                RunStatus.FAILED,
                RunStatus.CANCELLED,
            }:
                self._discard_subscriber_locked(run_id, condition)
                return True
        try:
            with condition:
                condition.wait(timeout=timeout)
        finally:
            with self._lock:
                self._discard_subscriber_locked(run_id, condition)
        with self._lock:
            return run_id in self._jobs

    def _discard_subscriber_locked(
        self, run_id: str, condition: threading.Condition
    ) -> None:
        """Remove a subscriber condition. Caller must hold ``self._lock``."""
        subscribers = self._subscribers.get(run_id)
        if not subscribers:
            return
        try:
            subscribers.remove(condition)
        except ValueError:
            pass

    def _execute_run(
        self,
        run_id: str,
        seed_papers: list[str],
        model_ids: list[str],
        settings: Settings,
        *,
        resume: RunCheckpoint | None = None,
        user_prompt: str | None = None,
        evaluation_mode: EvaluationMode = EvaluationMode.DEFAULT,
        cutoff_date: str | None = None,
        hindsight_ground_truth_days: int | None = None,
        input_mode: InputMode = InputMode.GENERATION,
        reconstruction_mode: ReconstructionMode = ReconstructionMode.DEFAULT,
        judge_model_ids: list[str] | None = None,
        composer_seed_count: int | None = None,
    ) -> None:
        if self._is_cancel_requested(run_id):
            self._finalize_cancelled(run_id, settings)
            return

        if resume is not None:
            if resume.benchmark_remaining_seeds:
                seed_papers = list(resume.benchmark_remaining_seeds)
            elif resume.launch_phase in {"precheck", "resolve", "ready"} and resume.launch_all_seeds:
                seed_papers = list(resume.launch_all_seeds)
            elif str(resume.seed_query or "").strip():
                seed_papers = normalize_seed_queries(resume.seed_query)
            elif not seed_papers:
                from ai_professor.pipeline.derive_multi_agent import load_frozen_refs_bundle

                frozen = load_frozen_refs_bundle(self._run_dir(run_id, settings))
                if frozen is not None:
                    seed_papers = frozen.seed_refs_in_order()
            user_prompt = resume.user_prompt or user_prompt
            evaluation_mode = resume.evaluation_mode
            cutoff_date = resume.cutoff_date or cutoff_date
            hindsight_ground_truth_days = (
                resume.hindsight_ground_truth_days or hindsight_ground_truth_days
            )
            input_mode = resume.input_mode
            reconstruction_mode = normalize_reconstruction_mode(resume.reconstruction_mode)
            if not judge_model_ids and resume.judge_model_ids:
                judge_model_ids = resume.judge_model_ids
        else:
            with self._lock:
                job = self._jobs.get(run_id)
            if job is not None:
                reconstruction_mode = normalize_reconstruction_mode(job.reconstruction_mode)
            reconstruction_mode = normalize_reconstruction_mode(reconstruction_mode)
            if not is_reconstruction_mode(input_mode):
                reconstruction_mode = ReconstructionMode.DEFAULT

        self._update_job(
            run_id,
            status=RunStatus.RUNNING,
            progress_message="Starting pipeline",
        )
        self._append_event(
            run_id,
            "pipeline_progress",
            {"message": "Starting pipeline"},
            progress_message="Starting pipeline",
            settings=settings,
        )

        orchestrator = PipelineOrchestrator(settings)
        result: PipelineResult | None = None
        orch_resume = resume

        try:
            if self._is_cancel_requested(run_id):
                self._finalize_cancelled(run_id, settings)
                return

            from ai_professor.pipeline.derive_multi_agent import load_frozen_refs_bundle

            run_dir = self._run_dir(run_id, settings)
            frozen_bundle = load_frozen_refs_bundle(run_dir)
            source_run_id = None
            with self._lock:
                current = self._jobs.get(run_id)
                if current is not None:
                    source_run_id = current.source_run_id
            if frozen_bundle is not None:
                source_run_id = source_run_id or frozen_bundle.source_run_id
                # Derived Multi-agent runs always have frozen_refs.json. Never fall back
                # to Default after interrupt/continue (checkpoint may still say DEFAULT).
                reconstruction_mode = ReconstructionMode.MULTI_AGENT
                with self._lock:
                    current = self._jobs.get(run_id)
                    if current is not None:
                        current.reconstruction_mode = reconstruction_mode
                # Keep resume remaining-seeds when retrying; only fall back to full
                # frozen order when the caller did not already pin a seed subset.
                if resume is None or not resume.benchmark_remaining_seeds:
                    seed_papers = frozen_bundle.seed_refs_in_order() or seed_papers

            if (
                frozen_bundle is None
                and needs_reconstruction_launch_phases(
                    input_mode, resume, is_reconstruction_mode=is_reconstruction_mode
                )
            ):
                with self._lock:
                    current = self._jobs.get(run_id)
                    launch_csv_id = (current.seed_csv_id if current else None) or (
                        resume.seed_csv_id if resume else None
                    )
                    launch_csv_name = (current.seed_csv_filename if current else None) or (
                        resume.seed_csv_filename if resume else None
                    )
                    if current is not None:
                        if launch_csv_id and not current.seed_csv_id:
                            current.seed_csv_id = launch_csv_id
                        if launch_csv_name and not current.seed_csv_filename:
                            current.seed_csv_filename = launch_csv_name
                ready_seeds, _titles = run_reconstruction_launch_phases(
                    run_id=run_id,
                    seed_papers=seed_papers,
                    model_ids=model_ids,
                    settings=settings,
                    resume=resume,
                    user_prompt=user_prompt,
                    evaluation_mode=evaluation_mode,
                    cutoff_date=cutoff_date,
                    hindsight_ground_truth_days=hindsight_ground_truth_days,
                    input_mode=input_mode,
                    judge_model_ids=judge_model_ids,
                    seed_csv_id=launch_csv_id,
                    seed_csv_filename=launch_csv_name,
                    is_cancel_requested=lambda: self._is_cancel_requested(run_id),
                    append_event=self._append_event,
                    update_job=self._update_job,
                )
                seed_papers = ready_seeds
                if not (
                    resume
                    and (
                        resume.benchmark_remaining_seeds
                        or resume.benchmark_completed_results
                        or resume.benchmark_all_cases
                    )
                ):
                    orch_resume = None

            seed_input: str | list[str] = seed_papers if len(seed_papers) > 1 else seed_papers[0]

            def on_progress(event_type: str, payload: dict[str, Any]) -> None:
                if event_type in {"llm_token", "llm_stream_end", "llm_usage"}:
                    fields = {}
                    if event_type == "llm_usage" and isinstance(payload, dict) and payload.get("spend"):
                        fields["model_spend"] = payload.get("spend")
                    self._append_event(
                        run_id,
                        event_type,
                        payload,
                        settings=settings,
                        job_fields=fields or None,
                    )
                    return
                if event_type == "llm_stream_start":
                    message = self._progress_message(event_type, payload)
                    self._append_event(
                        run_id,
                        event_type,
                        payload,
                        progress_message=message,
                        settings=settings,
                    )
                    return
                message = self._progress_message(event_type, payload)
                fields: dict[str, Any] = {}
                if event_type == "run_started":
                    fields["seed_paper_id"] = payload.get("seed_paper_id")
                    resolved_title = payload.get("seed_paper_title")
                    fields["seed_paper_title"] = resolved_title
                    if resolved_title and len(seed_papers) == 1:
                        fields["seed_paper_titles"] = [resolved_title]
                    with self._lock:
                        current = self._jobs.get(run_id)
                    if current and current.seed_csv_id:
                        payload["seed_csv_id"] = current.seed_csv_id
                        if current.seed_csv_filename:
                            payload["seed_csv_filename"] = current.seed_csv_filename
                self._append_event(
                    run_id,
                    event_type,
                    payload,
                    progress_message=message,
                    settings=settings,
                    job_fields=fields,
                )


            with self._lock:
                _budget_job = self._jobs.get(run_id)
                _job_budget = getattr(_budget_job, "per_model_budget_usd", None) if _budget_job else None
            budget = float(
                _job_budget
                if _job_budget is not None
                else settings.default_per_model_budget_usd
            )

            def _cost_on_update(payload: dict[str, Any]) -> None:
                spend = payload.get("spend") or {}
                with self._lock:
                    current = self._jobs.get(run_id)
                    if current is not None:
                        current.model_spend = spend
                        current.updated_at = datetime.now(timezone.utc)
                self._persist_model_spend(run_id, spend, settings=settings)

            def _cost_on_waiting(payload: dict[str, Any]) -> None:
                spend = payload.get("spend") or payload
                model_id = payload.get("model_id") or (spend.get("waiting_model_id") if isinstance(spend, dict) else None)
                message = f"Budget exceeded for {model_id}; waiting for approval"
                self._append_event(
                    run_id,
                    "budget_exceeded",
                    payload if isinstance(payload, dict) else {"spend": payload},
                    progress_message=message,
                    settings=settings,
                    job_fields={
                        "status": RunStatus.WAITING_BUDGET,
                        "progress_message": message,
                        "model_spend": spend if isinstance(spend, dict) and "models" in spend else payload.get("spend"),
                    },
                )
                self._persist_model_spend(
                    run_id,
                    spend if isinstance(spend, dict) else payload.get("spend"),
                    settings=settings,
                )

            pricing_by_model: dict[str, dict | None] = {}
            try:
                with OpenRouterClient(settings) as _price_client:
                    for item in _price_client.list_models():
                        mid = str(item.get("id") or "")
                        if mid:
                            pricing = item.get("pricing")
                            pricing_by_model[mid] = pricing if isinstance(pricing, dict) else None
            except Exception:
                pricing_by_model = {}
            # Also seed selected models with empty pricing placeholders.
            for mid in model_ids:
                pricing_by_model.setdefault(mid, None)

            cost_tracker = CostTracker(
                per_model_budget_usd=budget,
                pricing_by_model=pricing_by_model,
                on_update=_cost_on_update,
                on_waiting=_cost_on_waiting,
                should_cancel=lambda: self._is_cancel_requested(run_id),
            )
            with self._lock:
                self._cost_trackers[run_id] = cost_tracker
                current = self._jobs.get(run_id)
                if current is not None:
                    current.per_model_budget_usd = budget
                    current.model_spend = cost_tracker.snapshot()

            result = orchestrator.run(
                seed_input,
                run_id=run_id,
                model_ids=model_ids,
                on_progress=on_progress,
                should_cancel=lambda: self._is_cancel_requested(run_id),
                resume=orch_resume,
                user_prompt=user_prompt,
                evaluation_mode=evaluation_mode,
                cutoff_date=cutoff_date,
                hindsight_ground_truth_days=hindsight_ground_truth_days,
                input_mode=input_mode,
                reconstruction_mode=reconstruction_mode,
                judge_model_ids=judge_model_ids,
                composer_seed_count=composer_seed_count,
                frozen_refs=frozen_bundle,
                source_run_id=source_run_id,
                cost_tracker=cost_tracker,
            )

            results = result if isinstance(result, list) else [result]
            primary = results[0]

            completed_at = datetime.now(timezone.utc)
            with self._lock:
                job = self._jobs.get(run_id)
                seed_titles = list(job.seed_paper_titles) if job and job.seed_paper_titles else []
            if not seed_titles:
                seed_titles = _resolve_display_titles(seed_papers, settings)
            if len(seed_titles) < len(results):
                seed_titles.extend(
                    item.seed_paper_title
                    for item in results[len(seed_titles) :]
                    if item.seed_paper_title
                )

            canonical_seeds = _seed_papers_from_results(results)
            if len(canonical_seeds) >= len(seed_papers):
                seed_papers = canonical_seeds

            update_fields: dict[str, Any] = {
                "status": RunStatus.COMPLETED,
                "progress_message": "Run completed",
                "result": primary if len(results) == 1 else None,
                "results": results,
                "seed_paper_id": primary.seed_paper_id,
                "seed_paper_title": primary.seed_paper_title if len(results) == 1 else None,
                "seed_paper_titles": seed_titles,
                "evaluation_mode": primary.evaluation_mode,
                "cutoff_date": primary.cutoff_date,
                "hindsight_ground_truth_days": primary.hindsight_ground_truth_days,
                "error": None,
                "completed_at": completed_at,
            }
            if orch_resume is not None and orch_resume.benchmark_append_mode:
                appended_seeds = normalize_seed_queries(orch_resume.seed_query)
                update_fields["seed_papers"] = appended_seeds
                update_fields["seed_paper"] = appended_seeds[0]
                update_fields["seed_paper_titles"] = _resolve_display_titles(appended_seeds, settings)
            elif len(canonical_seeds) >= len(seed_papers):
                update_fields["seed_papers"] = canonical_seeds
                update_fields["seed_paper"] = canonical_seeds[0]
                if len(seed_titles) == len(canonical_seeds):
                    update_fields["seed_paper_titles"] = seed_titles

            self._update_job(run_id, **update_fields)
        except RunCancelledError:
            if result is not None:
                cancelled_results = result if isinstance(result, list) else [result]
                self._update_job(run_id, result=cancelled_results[0], results=cancelled_results)
            self._finalize_cancelled(run_id, settings)
        except Exception as exc:
            logger.exception("Run %s failed", run_id)
            completed_at = datetime.now(timezone.utc)
            error_text = str(exc)
            if result is not None:
                failed_results = result if isinstance(result, list) else [result]
                self._update_job(run_id, result=failed_results[0], results=failed_results)
            elif resume is not None and resume.benchmark_completed_results:
                prior_results = list(resume.benchmark_completed_results)
                primary = prior_results[0]
                run_dir = self._run_dir(run_id, settings)
                # Keep a newer on-disk checkpoint if the in-memory resume is stale
                # (e.g. continue started from an old snapshot, then progressed further).
                existing = load_checkpoint(run_dir)
                existing_count = (
                    len(existing.benchmark_completed_results)
                    if existing is not None
                    else 0
                )
                if existing_count <= len(prior_results):
                    save_benchmark_checkpoint(run_dir, resume)
                    results_to_keep = prior_results
                else:
                    assert existing is not None
                    results_to_keep = list(existing.benchmark_completed_results)
                    primary = results_to_keep[0]
                progress = (
                    "Append interrupted"
                    if resume.benchmark_append_mode
                    else "Run interrupted"
                )
                self._update_job(
                    run_id,
                    status=RunStatus.COMPLETED,
                    progress_message=progress,
                    error=error_text,
                    result=primary if len(results_to_keep) == 1 else None,
                    results=results_to_keep,
                    completed_at=completed_at,
                )
                self._append_event(
                    run_id,
                    "run_failed",
                    {"error": error_text, "append_mode": bool(resume.benchmark_append_mode)},
                    settings=settings,
                )
                return
            self._update_job(
                run_id,
                status=RunStatus.FAILED,
                progress_message="Run failed",
                error=error_text,
                completed_at=completed_at,
            )
            self._append_event(
                run_id,
                "run_failed",
                {"error": error_text},
                settings=settings,
            )
            self._persist_failed_run(
                run_id,
                settings,
                error=error_text,
                completed_at=completed_at,
            )
        finally:
            with self._lock:
                self._cancel_requested.discard(run_id)

    def _finalize_cancelled(self, run_id: str, settings: Settings) -> None:
        completed_at = datetime.now(timezone.utc)
        error_text = "Run cancelled by user"
        self._update_job(
            run_id,
            status=RunStatus.CANCELLED,
            progress_message="Run cancelled",
            error=error_text,
            completed_at=completed_at,
        )
        self._append_event(
            run_id,
            "run_cancelled",
            {"error": error_text},
            settings=settings,
        )
        self._persist_failed_run(
            run_id,
            settings,
            error=error_text,
            completed_at=completed_at,
        )

    def _append_event(
        self,
        run_id: str,
        event_type: str,
        payload: dict[str, Any],
        *,
        progress_message: str | None = None,
        settings: Settings | None = None,
        job_fields: dict[str, Any] | None = None,
    ) -> None:
        settings = settings or get_settings()
        stored_payload = maybe_spill_payload(
            payload,
            artifacts_dir=self._artifacts_dir(run_id, settings, create=True),
            label=event_type,
            threshold_bytes=settings.large_output_threshold_bytes,
        )
        event = RunEvent(event_type=event_type, payload=stored_payload)
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return
            job.events.append(event)
            job.updated_at = datetime.now(timezone.utc)
            if progress_message:
                job.progress_message = progress_message
            if job_fields:
                for key, value in job_fields.items():
                    setattr(job, key, value)
            subscribers = list(self._subscribers.get(run_id, []))
        for condition in subscribers:
            with condition:
                condition.notify_all()

    def _update_job(self, run_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return
            for key, value in fields.items():
                setattr(job, key, value)
            job.updated_at = datetime.now(timezone.utc)
            subscribers = list(self._subscribers.get(run_id, []))
        for condition in subscribers:
            with condition:
                condition.notify_all()

    def _persist_failed_run(
        self,
        run_id: str,
        settings: Settings,
        *,
        error: str,
        completed_at: datetime,
    ) -> None:
        job = self.get_job(run_id)
        if job is None:
            return
        payload = {
            "run_id": run_id,
            "seed_paper": job.seed_paper,
            "seed_papers": job.seed_papers or [job.seed_paper],
            "user_prompt": job.user_prompt,
            "seed_paper_id": job.seed_paper_id,
            "seed_paper_title": job.seed_paper_title,
            "seed_paper_titles": job.seed_paper_titles or _collect_seed_paper_titles(job),
            "selected_models": job.selected_models,
            "error": error,
            "created_at": job.created_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "events": [event.model_dump(mode="json") for event in job.events],
        }
        failed_path = self._run_dir(run_id, settings) / "failed.json"
        failed_path.parent.mkdir(parents=True, exist_ok=True)
        failed_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _persist_job_summary(
        run_id: str,
        settings: Settings,
        *,
        seed_papers: list[str],
        results: list[PipelineResult],
    ) -> None:
        if len(results) <= 1:
            return
        summary_path = self._run_dir(run_id, settings) / "job_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_id": run_id,
            "seed_papers": seed_papers,
            "user_prompt": user_prompt,
            "results": [result.model_dump(mode="json") for result in results],
        }
        summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _audit_paths_for_run_dir(run_dir: Path) -> list[Path]:
        paper_audits = sorted(run_dir.glob("p*/audit.jsonl"))
        if paper_audits:
            return paper_audits
        top_level = run_dir / "audit.jsonl"
        if top_level.is_file():
            return [top_level]
        return sorted(run_dir.glob("**/audit.jsonl"))

    @staticmethod
    def _attach_audit_events(job: RunJob, run_dir: Path) -> None:
        if job.events:
            return
        events: list[RunEvent] = []
        for audit_path in RunJobManager._audit_paths_for_run_dir(run_dir):
            events.extend(RunJobManager._parse_audit_events(audit_path))
        if not events:
            return
        events.sort(key=lambda event: event.timestamp)
        job.events = events
        if events[0].timestamp:
            job.created_at = events[0].timestamp

    @classmethod
    def _persist_model_spend(
        cls,
        run_id: str,
        snapshot: Any,
        *,
        settings: Settings | None = None,
    ) -> None:
        if not isinstance(snapshot, dict) or not snapshot.get("models"):
            return
        try:
            run_dir = cls._run_dir(run_id, settings)
        except Exception:
            return
        if not run_dir.is_dir():
            return
        try:
            (run_dir / "spend.json").write_text(
                json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError:
            pass

    @staticmethod
    def _attach_model_spend(job: RunJob, run_dir: Path) -> None:
        if job.model_spend:
            return
        spend_path = run_dir / "spend.json"
        if not spend_path.is_file():
            return
        try:
            snapshot = json.loads(spend_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(snapshot, dict):
            return
        job.model_spend = snapshot
        budget = snapshot.get("per_model_budget_usd")
        if budget is not None:
            try:
                job.per_model_budget_usd = float(budget)
            except (TypeError, ValueError):
                pass

    def _hydrate_job_events_from_disk(self, run_id: str) -> None:
        try:
            settings = get_settings()
        except Exception:
            settings = None
        run_dir = self._run_dir(run_id, settings)
        if not run_dir.is_dir():
            return
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None or job.events:
                return
        events: list[RunEvent] = []
        for audit_path in self._audit_paths_for_run_dir(run_dir):
            events.extend(self._parse_audit_events(audit_path))
        if not events:
            return
        events.sort(key=lambda event: event.timestamp)
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None or job.events:
                return
            job.events = events
            if events[0].timestamp:
                job.created_at = events[0].timestamp

    @staticmethod
    def _parse_audit_events(audit_path: Path) -> list[RunEvent]:
        events: list[RunEvent] = []
        for line in audit_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            timestamp_raw = raw.get("timestamp")
            timestamp = (
                datetime.fromisoformat(str(timestamp_raw).replace("Z", "+00:00"))
                if timestamp_raw
                else datetime.now(timezone.utc)
            )
            events.append(
                RunEvent(
                    timestamp=timestamp,
                    event_type=str(raw.get("event_type", "")),
                    payload=raw.get("payload") or {},
                )
            )
        return events

    @classmethod
    def _load_failed_run(cls, run_id: str, failed_path: Path) -> RunJob | None:
        try:
            payload = json.loads(failed_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        events = [
            RunEvent.model_validate(event)
            for event in payload.get("events") or []
        ]
        created_at = payload.get("created_at")
        completed_at = payload.get("completed_at")
        return RunJob(
            run_id=run_id,
            seed_paper=str(payload.get("seed_paper") or payload.get("seed_paper_id") or ""),
            seed_paper_id=payload.get("seed_paper_id"),
            seed_paper_title=payload.get("seed_paper_title"),
            selected_models=list(payload.get("selected_models") or []),
            status=RunStatus.FAILED,
            progress_message="Run failed",
            events=events,
            error=str(payload.get("error") or "Run failed"),
            created_at=(
                datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
                if created_at
                else datetime.now(timezone.utc)
            ),
            completed_at=(
                datetime.fromisoformat(str(completed_at).replace("Z", "+00:00"))
                if completed_at
                else None
            ),
        )

    @classmethod
    def _load_incomplete_run_from_audit(cls, audit_path: Path) -> RunJob | None:
        run_id = audit_path.parent.name
        events = cls._parse_audit_events(audit_path)
        if not events:
            return None
        started = next((event for event in events if event.event_type == "run_started"), None)
        if started is None:
            return None
        payload = started.payload
        participants = payload.get("participants") or {}
        seed_papers = _seed_papers_from_payload(
            seed_query=str(payload.get("seed_query") or payload.get("seed_paper_id") or ""),
            seed_queries=payload.get("seed_queries"),
        )
        seed_paper_titles = _seed_paper_titles_for(
            seed_papers,
            existing=[str(payload.get("seed_paper_title") or "")] if payload.get("seed_paper_title") else None,
            resolve_missing=False,
        )
        csv_id = str(payload.get("seed_csv_id") or "").strip() or None
        csv_name = str(payload.get("seed_csv_filename") or "").strip() or None
        return RunJob(
            run_id=run_id,
            seed_paper=seed_papers[0] if seed_papers else str(payload.get("seed_query") or payload.get("seed_paper_id") or ""),
            seed_papers=seed_papers,
            seed_paper_id=payload.get("seed_paper_id"),
            seed_paper_title=payload.get("seed_paper_title"),
            seed_paper_titles=seed_paper_titles,
            seed_csv_id=csv_id,
            seed_csv_filename=csv_name,
            selected_models=list(participants.values()),
            status=RunStatus.FAILED,
            progress_message="Run failed",
            events=events,
            error="Run did not complete.",
            created_at=events[0].timestamp,
            completed_at=events[-1].timestamp,
        )

    @staticmethod
    def _progress_message(event_type: str, payload: dict[str, Any]) -> str:
        if event_type == "run_started":
            title = payload.get("seed_paper_title", "")
            paper_id = payload.get("seed_paper_id", "")
            if is_reconstruction_mode(payload.get("input_mode", "")):
                count = payload.get("seed_paper_count") or len(payload.get("seed_papers") or [])
                return f"Reconstruction benchmark started ({count} seed papers)"
            if title:
                return f"Loaded seed paper: {title}"
            return f"Loaded seed paper: {paper_id}"
        if event_type == "references_resolved":
            resolved = payload.get("resolved_count", 0)
            total = payload.get("reference_count", 0)
            return f"Resolved {resolved}/{total} references"
        if event_type == "ground_truth_extracted":
            title = payload.get("seed_paper_title", "")
            return f"Ground truth extracted: {title}"
        if event_type == "reconstruction_judged":
            proposer = payload.get("proposer", "")
            verdict = payload.get("verdict", "")
            return f"[{proposer}] Judge verdict: {verdict or 'no_match'}"
        if event_type == "benchmark_completed":
            models = payload.get("per_model") or []
            if not models:
                return "Reconstruction benchmark completed"
            best = max(models, key=lambda item: item.get("match_rate", 0))
            return (
                f"Benchmark complete · best match rate: "
                f"{best.get('proposer', '?')} ({best.get('match_rate', 0):.0%})"
            )
        if event_type == "hypotheses_generated":
            count = payload.get("hypothesis_count", 0)
            proposer = payload.get("proposer", "")
            prefix = f"[{proposer}] " if proposer else ""
            return f"{prefix}Generated {count} reference-grounded hypotheses"
        if event_type == "blind_reconstruction_scored":
            score = payload.get("best_score", 0)
            proposer = payload.get("proposer", "")
            prefix = f"[{proposer}] " if proposer else ""
            return f"{prefix}Blind reconstruction score: {score}"
        if event_type == "semantic_cosine_scored":
            score = payload.get("best_cosine_score", 0)
            proposer = payload.get("proposer", "")
            backend = payload.get("cosine_similarity_backend", "specter2")
            prefix = f"[{proposer}] " if proposer else ""
            return f"{prefix}Seed paper cosine similarity ({backend}): {score}"
        if event_type == "reconstruction_completed":
            proposer = payload.get("proposer", "")
            score = payload.get("best_score", 0)
            cosine = payload.get("best_cosine_score", 0)
            return f"[{proposer}] reconstruction complete · cosine {cosine} · blind {score}"
        if event_type == "run_continued":
            completed = payload.get("completed_sessions", 0)
            partial = payload.get("partial_session")
            if partial:
                return f"Resuming from [{partial}] ({completed} sessions already done)"
            return f"Resuming pipeline ({completed} sessions already done)"
        if event_type == "seed_precheck_started":
            checked = payload.get("checked", 0)
            total = payload.get("total", 0)
            pct = int(100 * checked / total) if total else 0
            return f"Prechecking seeds {checked}/{total} ({pct}%)"
        if event_type == "seed_precheck_checked":
            checked = payload.get("checked", 0)
            total = payload.get("total", 0)
            pct = int(100 * checked / total) if total else 0
            return f"Prechecking seeds {checked}/{total} ({pct}%)"
        if event_type == "seed_precheck_completed":
            ready = payload.get("ready_count", 0)
            total = payload.get("total", 0)
            return f"Precheck passed: {ready}/{total} ready"
        if event_type == "seed_precheck_failed":
            ready = payload.get("ready_count", 0)
            total = payload.get("total", 0)
            return f"Seed precheck failed: {ready}/{total} ready"
        if event_type == "seed_resolve_started":
            resolved = payload.get("resolved", 0)
            total = payload.get("total", 0)
            pct = int(100 * resolved / total) if total else 0
            return f"Resolving papers {resolved}/{total} ({pct}%)"
        if event_type == "seed_resolve_progress":
            resolved = payload.get("resolved", 0)
            total = payload.get("total", 0)
            pct = int(100 * resolved / total) if total else 0
            return f"Resolving papers {resolved}/{total} ({pct}%)"
        if event_type == "seed_resolve_completed":
            total = payload.get("total", 0)
            return f"Resolved {total} seed paper(s)"
        if event_type == "pipeline_progress":
            return str(payload.get("message") or "Working…")
        if event_type == "idea_generated":
            title = payload.get("idea", {}).get("title", "New idea")
            proposer = payload.get("proposer", "")
            return f"[{proposer}] Generated idea"
        if event_type == "reviewer_report":
            reviewer = payload.get("reviewer", "reviewer")
            return f"[{reviewer}] completed review (round {payload.get('round', '?')})"
        if event_type == "llm_stream_start":
            label = payload.get("label") or payload.get("phase") or "Generating"
            model = payload.get("model") or payload.get("model_id") or ""
            return f"[{model}] {label}" if model else str(label)
        if event_type == "llm_token":
            return "Streaming output"
        if event_type == "llm_stream_end":
            return "Generation complete"
        if event_type == "gate_ballot":
            reviewer = payload.get("reviewer", "reviewer")
            return f"[{reviewer}] submitted gate vote"
        if event_type == "review_round":
            proposer = payload.get("proposer", "")
            reviewers = payload.get("reviewers") or [
                report.get("reviewer")
                for report in payload.get("reports", [])
                if isinstance(report, dict)
            ]
            reviewer_text = ", ".join(reviewers) if reviewers else "reviewers"
            return f"Round {payload.get('round', '?')}: {reviewer_text} reviewing [{proposer}]"
        if event_type == "defense_round":
            proposer = payload.get("proposer", "")
            return f"Round {payload.get('round', '?')}: [{proposer}] defending/revising"
        if event_type == "session_completed":
            proposer = payload.get("proposer", "")
            passed = payload.get("passed_gate", False)
            status = "passed gate" if passed else "rejected"
            return f"[{proposer}] session {status}"
        if event_type == "tournament_started":
            count = payload.get("candidate_count", 0)
            rounds = payload.get("round_count", 0)
            return f"Swiss tournament started with {count} candidates · {rounds} rounds"
        if event_type == "tournament_match":
            judge = payload.get("judge", "judge")
            return f"Tournament match judged by [{judge}]"
        if event_type == "run_stopping":
            return "Stopping pipeline"
        if event_type == "hindsight_scored":
            proposer = payload.get("proposer", "")
            score = payload.get("score", 0)
            return f"[{proposer}] HindSight score: {score:.3f}"
        if event_type == "paper_started":
            query = payload.get("seed_query", "")
            index = payload.get("paper_index", 0) + 1
            total = payload.get("paper_total", 1)
            return f"Paper {index}/{total}: {query}"
        if event_type == "paper_completed":
            title = payload.get("seed_paper_title", "")
            index = payload.get("paper_index", 0) + 1
            total = payload.get("paper_total", 1)
            if title:
                return f"Paper {index}/{total} finished: {title}"
            return f"Paper {index}/{total} finished"
        if event_type == "run_completed":
            count = payload.get("paper_count", 1)
            if count > 1:
                return f"All {count} papers finished"
            return "Pipeline finished"
        if event_type == "run_failed":
            return "Pipeline failed"
        if event_type == "run_cancelled":
            return "Run cancelled"
        return event_type.replace("_", " ").title()


_manager: RunJobManager | None = None


def _default_log_output_dir() -> Path:
    return Settings.model_fields["log_output_dir"].default


def get_job_manager() -> RunJobManager:
    global _manager
    if _manager is None:
        _manager = RunJobManager()
        runs_dir = _default_log_output_dir()
        try:
            runs_dir = get_settings().log_output_dir
        except Exception:
            pass

        def _load_history() -> None:
            try:
                logger.info("Loading historical runs from %s", runs_dir)
                _manager.load_historical_runs(runs_dir)
                _manager.init_ui_preferences(runs_dir)
                logger.info("Historical runs loaded (%s jobs)", len(_manager._jobs))
            except Exception:
                logger.exception("Failed loading historical runs from %s", runs_dir)

        # Load in background so web startup is not blocked by large log trees.
        threading.Thread(
            target=_load_history,
            name="load-historical-runs",
            daemon=True,
        ).start()
    return _manager
