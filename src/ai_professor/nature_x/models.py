"""Data models for Nature X automation jobs."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class NatureXStatus(str, Enum):
    SEEN = "seen"
    FIELD_REVIEW = "field_review"
    SKIPPED = "skipped"
    QUEUED = "queued"
    RUNNING = "running"
    BUDGET_REVIEW = "budget_review"
    AWAITING_PUBLISH = "awaiting_publish"
    PUBLISHING = "publishing"
    PUBLISHED = "published"
    FAILED = "failed"
    REJECTED = "rejected"


AUTO_FIELDS: tuple[str, ...] = (
    "Astronomy",
    "Biology",
    "Chemistry",
    "Physics",
    "Medicine",
    "Materials",
    "CS/ML",
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class NatureXThreadPost(BaseModel):
    index: int
    text: str
    role: str | None = None


class NatureXJob(BaseModel):
    job_id: str
    status: NatureXStatus = NatureXStatus.SEEN
    nature_post_id: str
    nature_post_url: str | None = None
    nature_post_text: str = ""
    nature_post_created_at: str | None = None
    paper_url: str | None = None
    paper_doi: str | None = None
    paper_title: str | None = None
    paper_abstract: str | None = None
    field: str | None = None
    field_confidence: float | None = None
    field_reason: str | None = None
    field_needs_review: bool = False
    run_id: str | None = None
    run_error: str | None = None
    total_cost_usd: float | None = None
    x_thread: list[NatureXThreadPost] = Field(default_factory=list)
    edited_thread: list[NatureXThreadPost] | None = None
    published_post_ids: list[str] = Field(default_factory=list)
    publish_error: str | None = None
    skip_reason: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    started_at: datetime | None = None
    published_at: datetime | None = None

    def touch(self) -> None:
        self.updated_at = utc_now()

    def thread_for_publish(self) -> list[NatureXThreadPost]:
        if self.edited_thread:
            return list(self.edited_thread)
        return list(self.x_thread)

    def to_public_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class NatureXStoreState(BaseModel):
    nature_user_id: str | None = None
    since_id: str | None = None
    last_poll_at: datetime | None = None
    last_poll_error: str | None = None
    jobs: list[NatureXJob] = Field(default_factory=list)


class FieldDecisionRequest(BaseModel):
    field: str | None = None
    skip: bool = False
    skip_reason: str | None = None


class BudgetDecisionRequest(BaseModel):
    action: str = Field(..., description="continue | stop")
    raise_budget_by_usd: float | None = 1.0


class PublishDecisionRequest(BaseModel):
    action: str = Field(..., description="approve | reject")
    posts: list[NatureXThreadPost] | None = None
    reject_reason: str | None = None
