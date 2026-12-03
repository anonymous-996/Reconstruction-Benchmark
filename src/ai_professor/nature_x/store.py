"""JSON persistence for Nature X automation state."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from ai_professor.nature_x.models import NatureXJob, NatureXStoreState, NatureXStatus, utc_now


class NatureXStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.is_file():
            self._write(NatureXStoreState())

    def _read(self) -> NatureXStoreState:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return NatureXStoreState.model_validate(raw)
        except (OSError, json.JSONDecodeError, ValueError):
            return NatureXStoreState()

    def _write(self, state: NatureXStoreState) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def snapshot(self) -> NatureXStoreState:
        with self._lock:
            return self._read()

    def update(self, mutator) -> NatureXStoreState:
        with self._lock:
            state = self._read()
            mutator(state)
            self._write(state)
            return state

    def upsert_job(self, job: NatureXJob) -> NatureXJob:
        job.touch()

        def _mut(state: NatureXStoreState) -> None:
            for index, existing in enumerate(state.jobs):
                if existing.job_id == job.job_id:
                    state.jobs[index] = job
                    return
            state.jobs.insert(0, job)

        self.update(_mut)
        return job

    def get_job(self, job_id: str) -> NatureXJob | None:
        state = self.snapshot()
        for job in state.jobs:
            if job.job_id == job_id:
                return job
        return None

    def find_by_nature_post_id(self, nature_post_id: str) -> NatureXJob | None:
        state = self.snapshot()
        for job in state.jobs:
            if job.nature_post_id == nature_post_id:
                return job
        return None

    def find_by_doi(self, doi: str | None) -> NatureXJob | None:
        if not doi:
            return None
        needle = doi.lower().removeprefix("doi:")
        state = self.snapshot()
        for job in state.jobs:
            if (job.paper_doi or "").lower().removeprefix("doi:") == needle:
                return job
        return None

    def list_jobs(
        self,
        *,
        status: NatureXStatus | None = None,
        limit: int = 200,
    ) -> list[NatureXJob]:
        jobs = self.snapshot().jobs
        if status is not None:
            jobs = [job for job in jobs if job.status == status]
        return jobs[: max(1, limit)]

    def count_started_today(self, *, day_key: str) -> int:
        """Count jobs that entered RUNNING on the given UTC YYYY-MM-DD."""
        count = 0
        for job in self.snapshot().jobs:
            if job.started_at is None:
                continue
            if job.started_at.astimezone(tz=utc_now().tzinfo).date().isoformat() == day_key:
                count += 1
        return count
