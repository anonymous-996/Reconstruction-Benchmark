"""Background Nature X automation service."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from ai_professor.config import Settings, get_settings
from ai_professor.jobs.manager import get_job_manager
from ai_professor.jobs.models import EvaluationMode, InputMode, RunStatus
from ai_professor.nature_x.field_classifier import classify_paper_field
from ai_professor.nature_x.models import (
    AUTO_FIELDS,
    NatureXJob,
    NatureXStatus,
    NatureXStoreState,
    NatureXThreadPost,
    utc_now,
)
from ai_professor.nature_x.paper_parse import parse_nature_post
from ai_professor.nature_x.publisher import publish_reply_thread
from ai_professor.nature_x.store import NatureXStore
from ai_professor.nature_x.x_client import XAPIError, XClient, XCredentials
from ai_professor.search.seed_paper import resolve_seed_paper

logger = logging.getLogger(__name__)

_service_lock = threading.Lock()
_service: NatureXService | None = None


def _day_key(now: datetime | None = None) -> str:
    stamp = now or utc_now()
    return stamp.astimezone(timezone.utc).date().isoformat()


class NatureXService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.store = NatureXStore(Path(self.settings.nature_x_state_path))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._poll_lock = threading.Lock()

    def credentials(self) -> XCredentials:
        return XCredentials(
            api_key=self.settings.x_api_key,
            api_secret=self.settings.x_api_secret,
            bearer_token=self.settings.x_bearer_token,
            access_token=self.settings.x_access_token,
            access_token_secret=self.settings.x_access_token_secret,
        )

    def client(self) -> XClient:
        return XClient(self.credentials())

    def start(self) -> None:
        if not self.settings.nature_x_enabled:
            logger.info("Nature X automation disabled (NATURE_X_ENABLED=false)")
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="nature-x-service", daemon=True)
        self._thread.start()
        logger.info(
            "Nature X service started (poll every %ss, daily limit %s)",
            self.settings.nature_x_poll_interval_sec,
            self.settings.nature_x_daily_limit,
        )

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=5)

    def status(self) -> dict[str, Any]:
        state = self.store.snapshot()
        creds = self.credentials()
        counts: dict[str, int] = {}
        for job in state.jobs:
            counts[job.status.value] = counts.get(job.status.value, 0) + 1
        return {
            "enabled": self.settings.nature_x_enabled,
            "can_read": creds.can_read,
            "can_write": creds.can_write,
            "poll_interval_sec": self.settings.nature_x_poll_interval_sec,
            "daily_limit": self.settings.nature_x_daily_limit,
            "started_today": self.store.count_started_today(day_key=_day_key()),
            "last_poll_at": state.last_poll_at.isoformat() if state.last_poll_at else None,
            "last_poll_error": state.last_poll_error,
            "since_id": state.since_id,
            "job_counts": counts,
            "auto_fields": list(AUTO_FIELDS),
            "total_cost_gate_usd": self.settings.nature_x_total_cost_gate_usd,
            "per_model_budget_usd": self.settings.nature_x_per_model_budget_usd,
            "auto_budget_bump_usd": self.settings.nature_x_auto_budget_bump_usd,
        }

    def list_jobs(
        self,
        *,
        status: NatureXStatus | None = None,
        limit: int = 200,
    ) -> list[NatureXJob]:
        return self.store.list_jobs(status=status, limit=limit)

    def get_job(self, job_id: str) -> NatureXJob | None:
        return self.store.get_job(job_id)

    def _loop(self) -> None:
        # Stagger first tick slightly so web server finishes startup.
        # Nature timeline is polled hourly; run sync runs more often.
        self._stop.wait(3)
        sync_every = 30
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:  # noqa: BLE001
                logger.exception("Nature X tick failed")
            self._stop.wait(sync_every)

    def _should_poll_nature(self) -> bool:
        state = self.store.snapshot()
        if state.last_poll_at is None:
            return True
        age = (utc_now() - state.last_poll_at).total_seconds()
        return age >= float(self.settings.nature_x_poll_interval_sec)

    def tick(self) -> None:
        """One service cycle: optionally poll Nature, start queued jobs, sync run states."""
        with self._poll_lock:
            if self._should_poll_nature():
                self.poll_nature_posts()
            self.launch_queued_jobs()
            self.sync_running_jobs()

    def poll_nature_posts(self) -> int:
        creds = self.credentials()
        if not creds.can_read:
            self.store.update(lambda s: setattr(s, "last_poll_error", "X read credentials missing"))
            logger.warning("Nature X poll skipped: missing X_BEARER_TOKEN")
            return 0

        client = self.client()
        state = self.store.snapshot()
        nature_user_id = state.nature_user_id
        try:
            if not nature_user_id:
                user = client.get_user_by_username(self.settings.nature_x_username)
                nature_user_id = str(user["id"])
            tweets = client.get_user_tweets(
                nature_user_id,
                since_id=state.since_id,
                max_results=self.settings.nature_x_poll_max_results,
            )
        except XAPIError as exc:
            self.store.update(lambda s: setattr(s, "last_poll_error", str(exc)))
            logger.warning("Nature X poll failed: %s", exc)
            return 0

        # API returns newest first.
        newest_id = state.since_id
        created = 0
        for post in reversed(tweets):
            post_id = str(post.get("id") or "")
            if post_id and (newest_id is None or int(post_id) > int(newest_id)):
                newest_id = post_id
            parsed = parse_nature_post(post, username=self.settings.nature_x_username)
            if parsed is None:
                continue
            if self.store.find_by_nature_post_id(parsed.post_id):
                continue
            if parsed.paper_doi and self.store.find_by_doi(parsed.paper_doi):
                continue
            job = self._build_job_from_parsed(parsed)
            self.store.upsert_job(job)
            created += 1
            logger.info(
                "Nature X candidate %s field=%s status=%s",
                job.job_id,
                job.field,
                job.status.value,
            )

        def _mut(s: NatureXStoreState) -> None:
            s.nature_user_id = nature_user_id
            if newest_id:
                s.since_id = newest_id
            s.last_poll_at = utc_now()
            s.last_poll_error = None

        self.store.update(_mut)
        return created

    def _build_job_from_parsed(self, parsed) -> NatureXJob:
        abstract = None
        title = parsed.paper_title
        seed = parsed.paper_doi or parsed.paper_url
        if seed:
            try:
                paper = resolve_seed_paper(seed, settings=self.settings)
                title = title or getattr(paper, "title", None)
                abstract = getattr(paper, "abstract", None)
            except Exception as exc:  # noqa: BLE001
                logger.info("Seed resolve deferred for %s: %s", seed, exc)

        classification = classify_paper_field(
            title=title,
            abstract=abstract,
            paper_url=parsed.paper_url,
            post_text=parsed.text,
        )
        job = NatureXJob(
            job_id=f"nx-{utc_now().strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:6]}",
            nature_post_id=parsed.post_id,
            nature_post_url=parsed.post_url,
            nature_post_text=parsed.text,
            nature_post_created_at=parsed.created_at,
            paper_url=parsed.paper_url,
            paper_doi=parsed.paper_doi,
            paper_title=title,
            paper_abstract=abstract,
            field=classification.field,
            field_confidence=classification.confidence,
            field_reason=classification.reason,
            field_needs_review=classification.needs_review or not classification.auto_accept,
        )
        if not (job.paper_url or job.paper_doi):
            job.status = NatureXStatus.FAILED
            job.run_error = "Could not extract Nature paper URL/DOI from post"
        elif classification.auto_accept:
            job.status = NatureXStatus.QUEUED
        else:
            job.status = NatureXStatus.FIELD_REVIEW
            job.field_needs_review = True
        return job

    def decide_field(
        self,
        job_id: str,
        *,
        field: str | None = None,
        skip: bool = False,
        skip_reason: str | None = None,
    ) -> NatureXJob:
        job = self.store.get_job(job_id)
        if job is None:
            raise LookupError("Nature X job not found")
        if job.status != NatureXStatus.FIELD_REVIEW:
            raise RuntimeError(f"Job is not awaiting field review ({job.status.value})")
        if skip:
            job.status = NatureXStatus.SKIPPED
            job.skip_reason = skip_reason or "Skipped during field review"
            return self.store.upsert_job(job)
        if not field:
            raise ValueError("field is required unless skip=true")
        job.field = field
        job.field_needs_review = False
        job.field_reason = f"Human approved field → {field}"
        job.status = NatureXStatus.QUEUED
        return self.store.upsert_job(job)

    def launch_queued_jobs(self) -> int:
        started = 0
        started_today = self.store.count_started_today(day_key=_day_key())
        remaining = max(0, int(self.settings.nature_x_daily_limit) - started_today)
        if remaining <= 0:
            return 0
        for job in self.store.list_jobs(status=NatureXStatus.QUEUED, limit=50):
            if started >= remaining:
                break
            try:
                self._start_generation_x(job)
                started += 1
            except Exception as exc:  # noqa: BLE001
                job.status = NatureXStatus.FAILED
                job.run_error = str(exc)
                self.store.upsert_job(job)
                logger.exception("Failed to start Nature X job %s", job.job_id)
        return started

    def _start_generation_x(self, job: NatureXJob) -> NatureXJob:
        seed = job.paper_doi or job.paper_url
        if not seed:
            raise ValueError("Missing paper DOI/URL")
        manager = get_job_manager()
        models = list(self.settings.default_model_ids)
        run = manager.start_run(
            seed,
            models=models,
            settings=self.settings,
            evaluation_mode=EvaluationMode.X,
            input_mode=InputMode.GENERATION,
            per_model_budget_usd=float(self.settings.nature_x_per_model_budget_usd),
            seed_paper_titles=[job.paper_title] if job.paper_title else None,
            user_prompt=(
                f"Nature X automation job {job.job_id}. "
                f"Field={job.field or 'unknown'}. "
                "Compose a faithful successor-idea X thread for public scientific discussion."
            ),
        )
        job.run_id = run.run_id
        job.status = NatureXStatus.RUNNING
        job.started_at = utc_now()
        job.run_error = None
        return self.store.upsert_job(job)

    def sync_running_jobs(self) -> None:
        manager = get_job_manager()
        active = [
            job
            for job in self.store.list_jobs(limit=500)
            if job.status in {NatureXStatus.RUNNING, NatureXStatus.BUDGET_REVIEW}
            and job.run_id
        ]
        for job in active:
            run = manager.get_job(job.run_id)
            if run is None:
                continue
            spend = getattr(run, "model_spend", None) or {}
            total_cost = float(spend.get("total_cost_usd") or 0.0)
            job.total_cost_usd = total_cost

            if run.status == RunStatus.WAITING_BUDGET:
                gate = float(self.settings.nature_x_total_cost_gate_usd)
                if total_cost + 1e-9 < gate and job.status == NatureXStatus.RUNNING:
                    bump = float(self.settings.nature_x_auto_budget_bump_usd)
                    manager.approve_budget(
                        run.run_id,
                        raise_budget_by_usd=bump,
                    )
                    job.status = NatureXStatus.RUNNING
                    self.store.upsert_job(job)
                    logger.info(
                        "Nature X auto-approved +$%.2f for run %s (total=$%.2f < $%.2f)",
                        bump,
                        run.run_id,
                        total_cost,
                        gate,
                    )
                else:
                    job.status = NatureXStatus.BUDGET_REVIEW
                    self.store.upsert_job(job)
                continue

            if run.status == RunStatus.COMPLETED:
                thread = self._extract_thread(run)
                job.x_thread = thread
                if not thread:
                    job.status = NatureXStatus.FAILED
                    job.run_error = "Generation X completed without x_thread"
                else:
                    job.status = NatureXStatus.AWAITING_PUBLISH
                self.store.upsert_job(job)
                continue

            if run.status in {RunStatus.FAILED, RunStatus.CANCELLED}:
                job.status = NatureXStatus.FAILED
                job.run_error = run.error or f"Run {run.status.value}"
                self.store.upsert_job(job)

    @staticmethod
    def _extract_thread(run) -> list[NatureXThreadPost]:
        result = getattr(run, "result", None)
        x_thread = getattr(result, "x_thread", None) if result is not None else None
        if x_thread is None and getattr(run, "results", None):
            for item in run.results:
                maybe = getattr(item, "x_thread", None)
                if maybe is not None:
                    x_thread = maybe
                    break
        if x_thread is None:
            return []
        posts = getattr(x_thread, "posts", None) or []
        out: list[NatureXThreadPost] = []
        for post in posts:
            out.append(
                NatureXThreadPost(
                    index=int(getattr(post, "index", len(out) + 1)),
                    text=str(getattr(post, "text", "")),
                    role=getattr(post, "role", None),
                )
            )
        return out

    def decide_budget(
        self,
        job_id: str,
        *,
        action: str,
        raise_budget_by_usd: float | None = 1.0,
    ) -> NatureXJob:
        job = self.store.get_job(job_id)
        if job is None:
            raise LookupError("Nature X job not found")
        if job.status != NatureXStatus.BUDGET_REVIEW or not job.run_id:
            raise RuntimeError("Job is not awaiting budget review")
        manager = get_job_manager()
        if action == "stop":
            manager.cancel_run(job.run_id)
            job.status = NatureXStatus.FAILED
            job.run_error = "Stopped at total-cost gate by human reviewer"
            return self.store.upsert_job(job)
        if action != "continue":
            raise ValueError("action must be continue or stop")
        manager.approve_budget(
            job.run_id,
            raise_budget_by_usd=float(
                raise_budget_by_usd
                if raise_budget_by_usd is not None
                else self.settings.nature_x_auto_budget_bump_usd
            ),
        )
        job.status = NatureXStatus.RUNNING
        return self.store.upsert_job(job)

    def decide_publish(
        self,
        job_id: str,
        *,
        action: str,
        posts: list[NatureXThreadPost] | None = None,
        reject_reason: str | None = None,
        publish: bool = True,
    ) -> NatureXJob:
        job = self.store.get_job(job_id)
        if job is None:
            raise LookupError("Nature X job not found")
        if job.status != NatureXStatus.AWAITING_PUBLISH:
            raise RuntimeError("Job is not awaiting publish review")
        if action == "reject":
            job.status = NatureXStatus.REJECTED
            job.skip_reason = reject_reason or "Rejected at publish review"
            return self.store.upsert_job(job)
        if action != "approve":
            raise ValueError("action must be approve or reject")
        if posts:
            job.edited_thread = posts
        if not publish:
            # Approve content but leave unpublished (useful before write creds exist).
            return self.store.upsert_job(job)

        job.status = NatureXStatus.PUBLISHING
        self.store.upsert_job(job)
        try:
            ids = publish_reply_thread(
                self.client(),
                nature_post_id=job.nature_post_id,
                posts=job.thread_for_publish(),
            )
        except Exception as exc:  # noqa: BLE001
            job.status = NatureXStatus.AWAITING_PUBLISH
            job.publish_error = str(exc)
            return self.store.upsert_job(job)
        job.published_post_ids = ids
        job.publish_error = None
        job.published_at = utc_now()
        job.status = NatureXStatus.PUBLISHED
        return self.store.upsert_job(job)

    def force_poll(self) -> dict[str, Any]:
        created = self.poll_nature_posts()
        started = self.launch_queued_jobs()
        self.sync_running_jobs()
        return {"created": created, "started": started, "status": self.status()}


def get_nature_x_service() -> NatureXService:
    global _service
    with _service_lock:
        if _service is None:
            _service = NatureXService()
        return _service
