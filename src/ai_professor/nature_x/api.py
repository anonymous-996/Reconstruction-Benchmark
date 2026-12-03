"""HTTP API for Nature X automation reviews and status."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ai_professor.nature_x.models import (
    AUTO_FIELDS,
    BudgetDecisionRequest,
    FieldDecisionRequest,
    NatureXStatus,
    PublishDecisionRequest,
)
from ai_professor.nature_x.service import get_nature_x_service

router = APIRouter(prefix="/api/nature-x", tags=["nature-x"])


@router.get("/status")
async def nature_x_status():
    return get_nature_x_service().status()


@router.get("/jobs")
async def list_nature_x_jobs(status: str | None = None, limit: int = 100):
    service = get_nature_x_service()
    parsed = None
    if status:
        try:
            parsed = NatureXStatus(status)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid status: {status}") from exc
    jobs = service.list_jobs(status=parsed, limit=limit)
    return {
        "auto_fields": list(AUTO_FIELDS),
        "jobs": [job.to_public_dict() for job in jobs],
    }


@router.get("/jobs/{job_id}")
async def get_nature_x_job(job_id: str):
    job = get_nature_x_service().get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Nature X job not found")
    return job.to_public_dict()


@router.post("/jobs/{job_id}/field-decision")
async def field_decision(job_id: str, request: FieldDecisionRequest):
    try:
        job = get_nature_x_service().decide_field(
            job_id,
            field=request.field,
            skip=request.skip,
            skip_reason=request.skip_reason,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return job.to_public_dict()


@router.post("/jobs/{job_id}/budget-decision")
async def budget_decision(job_id: str, request: BudgetDecisionRequest):
    try:
        job = get_nature_x_service().decide_budget(
            job_id,
            action=request.action,
            raise_budget_by_usd=request.raise_budget_by_usd,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return job.to_public_dict()


@router.post("/jobs/{job_id}/publish-decision")
async def publish_decision(job_id: str, request: PublishDecisionRequest):
    try:
        job = get_nature_x_service().decide_publish(
            job_id,
            action=request.action,
            posts=request.posts,
            reject_reason=request.reject_reason,
            publish=True,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return job.to_public_dict()


@router.post("/poll")
async def force_poll():
    return get_nature_x_service().force_poll()
