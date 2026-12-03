"""FastAPI web application."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from starlette.staticfiles import StaticFiles

from ai_professor.config import get_settings
from ai_professor.jobs.run_layout import artifacts_dir as layout_artifacts_dir, run_dir as layout_run_dir
from ai_professor.search.seed_precheck import precheck_seed_papers_with_progress
from ai_professor.jobs.manager import get_job_manager, resolve_seed_papers_with_progress
from ai_professor.jobs.models import (
    AppendJudgeRequest,
    AppendJudgeResponse,
    AppendSeedsRequest,
    ConfigResponse,
    ContinueRunRequest,
    CsvImportResponse,
    DeriveMultiAgentRequest,
    EvaluationMode,
    InputMode,
    OpenRouterModelInfo,
    OpenRouterModelsResponse,
    RunJob,
    ApproveBudgetRequest,
    RunStatus,
    RunSummary,
    RunFavoritesResponse,
    RunFavoritesUpdate,
    ResolveSeedPapersRequest,
    PrecheckSeedPapersRequest,
    SeedPrecheckSummary,
    SessionRoundsResponse,
    SkipFailedSeedsRequest,
    StartRunRequest,
    StartRunResponse,
    UploadPaperResponse,
)
from ai_professor.llm.openrouter import OpenRouterClient, OpenRouterError
from ai_professor.models.enums import is_reconstruction_mode
from ai_professor.models.model_release import (
    earliest_allowed_hindsight_cutoff,
    is_hindsight_cutoff_allowed,
    model_release_date,
)
from ai_professor.models.participants import (
    MIN_PARTICIPANTS,
    RECONSTRUCTION_MIN_PARTICIPANTS,
    find_invalid_model_ids,
    min_participants_for_input_mode,
    normalize_model_id,
)
from ai_professor.search.arxiv_client import ArxivRateLimitError
from ai_professor.search.csv_seeds import (
    resolve_csv_file,
    resolve_run_csv_file,
    save_uploaded_csv,
)
from ai_professor.search.local_paper import (
    media_type_for_filename,
    resolve_local_paper_file,
    save_uploaded_paper,
)
from ai_professor.search.seed_paper import resolve_seed_paper
from ai_professor.nature_x.api import router as nature_x_router
from ai_professor.nature_x.service import get_nature_x_service

load_dotenv()

logger = logging.getLogger(__name__)

UPLOAD_PARSE_TIMEOUT_SEC = 90
_UPLOAD_PARSE_SEMAPHORE = asyncio.Semaphore(2)

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"


class NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response

_openrouter_models_cache: dict[str, object] = {
    "expires_at": 0.0,
    "models": [],
    "valid_ids": set(),
}


async def _get_openrouter_catalog() -> tuple[list[OpenRouterModelInfo], set[str]]:
    response = await list_openrouter_models()
    valid_ids = {model.id for model in response.models}
    return response.models, valid_ids


def _fetch_openrouter_raw_models(settings) -> list[dict[str, Any]]:
    with OpenRouterClient(settings) as client:
        return client.list_models()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    get_job_manager()
    nature_x = get_nature_x_service()
    nature_x.start()
    try:
        yield
    finally:
        nature_x.stop()


app = FastAPI(
    title="AI Professor",
    description="Multi-model adversarial research ideation with search-grounded verification.",
    version="0.1.0",
    lifespan=lifespan,
)

app.mount("/static", NoCacheStaticFiles(directory=STATIC_DIR), name="static")

app.include_router(nature_x_router)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/config", response_model=ConfigResponse)
async def get_config() -> ConfigResponse:
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc
    return ConfigResponse(
        default_models=settings.default_model_ids,
        min_models=MIN_PARTICIPANTS,
        reconstruction_min_models=RECONSTRUCTION_MIN_PARTICIPANTS,
        reconstruction_default_models=settings.reconstruction_default_model_ids,
        reconstruction_best_models=settings.reconstruction_best_model_ids,
        generation_best_models=settings.generation_best_model_ids,
        max_debate_rounds=settings.max_debate_rounds,
        evidence_search_max_results=settings.evidence_search_max_results,
        evidence_similarity_backend=settings.evidence_similarity_backend,
        semantic_scholar_enabled=settings.semantic_scholar_enabled,
        default_evaluation_mode=EvaluationMode.DEFAULT,
        hindsight_ground_truth_days=settings.hindsight_ground_truth_days,
        hindsight_similarity_backend=settings.hindsight_similarity_backend,
        hindsight_similarity_threshold=settings.effective_hindsight_similarity_threshold,
        reconstruction_judge_model=settings.reconstruction_judge_model,
        default_per_model_budget_usd=settings.default_per_model_budget_usd,
    )


@app.get("/api/openrouter/models", response_model=OpenRouterModelsResponse)
async def list_openrouter_models() -> OpenRouterModelsResponse:
    now = time.time()
    cached = _openrouter_models_cache.get("models")
    if cached and now < float(_openrouter_models_cache["expires_at"]):
        return OpenRouterModelsResponse(models=cached)  # type: ignore[arg-type]

    try:
        settings = get_settings()
        raw_models = await asyncio.to_thread(_fetch_openrouter_raw_models, settings)
    except OpenRouterError as exc:
        if cached:
            logger.warning("OpenRouter catalog fetch failed; using stale cache: %s", exc)
            return OpenRouterModelsResponse(models=cached)  # type: ignore[arg-type]
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        if cached:
            logger.warning("OpenRouter catalog fetch failed; using stale cache: %s", exc)
            return OpenRouterModelsResponse(models=cached)  # type: ignore[arg-type]
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    models = []
    for item in raw_models:
        model_id = item.get("id", "")
        if not model_id:
            continue
        created = item.get("created")
        release = model_release_date(model_id, created=created)
        models.append(
            OpenRouterModelInfo(
                id=model_id,
                name=item.get("name"),
                description=item.get("description"),
                context_length=item.get("context_length"),
                pricing=item.get("pricing"),
                created=created,
                release_date=release.isoformat() if release else None,
            )
        )
    models.sort(key=lambda item: item.id)
    _openrouter_models_cache["models"] = models
    _openrouter_models_cache["valid_ids"] = {model.id for model in models}
    _openrouter_models_cache["expires_at"] = now + 3600
    return OpenRouterModelsResponse(models=models)


@app.post("/api/papers/upload", response_model=list[UploadPaperResponse])
async def upload_papers(files: list[UploadFile] = File(...)) -> list[UploadPaperResponse]:
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required")
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc

    read_tasks = [upload.read() for upload in files]
    payloads = list(zip(await asyncio.gather(*read_tasks), [u.filename or "paper.pdf" for u in files]))

    def _save_one(data: bytes, filename: str) -> UploadPaperResponse:
        record = save_uploaded_paper(data, filename, settings)
        return UploadPaperResponse(
            paper_ref=record.paper_id,
            title=record.title,
            filename=filename,
            file_size=len(data),
        )

    async def _save_one_async(data: bytes, filename: str) -> UploadPaperResponse:
        async with _UPLOAD_PARSE_SEMAPHORE:
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(_save_one, data, filename),
                    timeout=UPLOAD_PARSE_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "Upload parse timed out for %s (%d bytes) after %ss",
                    filename,
                    len(data),
                    UPLOAD_PARSE_TIMEOUT_SEC,
                )
                raise HTTPException(
                    status_code=408,
                    detail=(
                        f"{filename}: processing timed out after {UPLOAD_PARSE_TIMEOUT_SEC}s "
                        "(PDF may be very large or malformed)"
                    ),
                ) from None
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"{filename}: {exc}") from exc

    uploaded = await asyncio.gather(
        *[_save_one_async(data, filename) for data, filename in payloads]
    )
    return list(uploaded)


@app.post("/api/seed-papers/import-csv", response_model=CsvImportResponse)
async def import_seed_papers_csv(file: UploadFile = File(...)) -> CsvImportResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="CSV file is required")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="CSV file is empty")
    try:
        settings = get_settings()
        saved = await asyncio.to_thread(save_uploaded_csv, raw, file.filename, settings=settings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc
    return CsvImportResponse(
        titles=saved.titles,
        count=len(saved.titles),
        csv_id=saved.csv_id,
        filename=saved.filename,
    )


@app.get("/api/seed-papers/csv/{csv_id}/file")
async def get_seed_csv_file(csv_id: str) -> FileResponse:
    if ".." in csv_id or "/" in csv_id or "\\" in csv_id:
        raise HTTPException(status_code=400, detail="Invalid CSV id")
    try:
        settings = get_settings()
        file_path, filename = await asyncio.to_thread(resolve_csv_file, csv_id, settings)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc
    return FileResponse(
        path=file_path,
        filename=filename,
        media_type="text/csv; charset=utf-8",
        content_disposition_type="inline",
    )


@app.post("/api/seed-papers/resolve-batch")
async def resolve_seed_papers_batch(request: ResolveSeedPapersRequest) -> StreamingResponse:
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc

    papers = request.seed_papers

    async def event_generator():
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def worker() -> None:
            try:
                for event in resolve_seed_papers_with_progress(papers, settings):
                    loop.call_soon_threadsafe(queue.put_nowait, event)
            except Exception as exc:
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {"type": "error", "message": str(exc)},
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=worker, daemon=True, name="resolve-seed-papers").start()
        while True:
            event = await queue.get()
            if event is None:
                break
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/seed-papers/precheck", response_model=SeedPrecheckSummary)
async def precheck_seed_papers(request: PrecheckSeedPapersRequest) -> SeedPrecheckSummary:
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc

    def worker() -> SeedPrecheckSummary:
        complete: dict[str, Any] | None = None
        for event in precheck_seed_papers_with_progress(request.seed_papers, settings):
            if event.get("type") == "complete":
                complete = event
        if complete is None:
            raise RuntimeError("Seed precheck did not complete")
        return SeedPrecheckSummary(
            total=int(complete["total"]),
            ready_count=int(complete["ready_count"]),
            failed_count=int(complete["failed_count"]),
            all_ready=bool(complete["all_ready"]),
            ready_ratio=float(complete.get("ready_ratio") or 0.0),
            launch_ready=bool(complete.get("launch_ready")),
            min_ready_ratio=float(complete.get("min_ready_ratio") or 0.7),
            results=list(complete.get("results") or []),
        )

    try:
        return await asyncio.to_thread(worker)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/seed-papers/precheck-batch")
async def precheck_seed_papers_batch(request: PrecheckSeedPapersRequest) -> StreamingResponse:
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc

    papers = request.seed_papers

    async def event_generator():
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        cancel_event = threading.Event()

        def worker() -> None:
            try:
                for event in precheck_seed_papers_with_progress(
                    papers,
                    settings,
                    should_cancel=cancel_event.is_set,
                ):
                    if cancel_event.is_set() and event.get("type") not in {"paused", "error"}:
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, event)
                    if event.get("type") == "paused":
                        break
            except Exception as exc:
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {"type": "error", "message": str(exc)},
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=worker, daemon=True, name="precheck-seed-papers").start()
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        finally:
            cancel_event.set()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/papers/local/{upload_id}/file")
async def get_local_paper_file(upload_id: str) -> FileResponse:
    if ".." in upload_id or "/" in upload_id or "\\" in upload_id:
        raise HTTPException(status_code=400, detail="Invalid paper id")
    try:
        settings = get_settings()
        file_path, filename = await asyncio.to_thread(resolve_local_paper_file, upload_id, settings)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return FileResponse(
        file_path,
        media_type=media_type_for_filename(filename),
        filename=filename,
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@app.post("/api/runs", response_model=StartRunResponse)
async def start_run(request: StartRunRequest) -> StartRunResponse:
    seed_papers = request.seed_papers or []
    if request.input_mode == InputMode.GENERATION and not seed_papers:
        raise HTTPException(status_code=400, detail="At least one seed paper is required")
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc

    model_ids = [normalize_model_id(model_id) for model_id in (request.models or settings.default_model_ids)]
    if len(model_ids) < min_participants_for_input_mode(
        request.input_mode,
        reconstruction_mode=request.reconstruction_mode,
    ):
        required = min_participants_for_input_mode(
            request.input_mode,
            reconstruction_mode=request.reconstruction_mode,
        )
        raise HTTPException(
            status_code=400,
            detail=f"Select at least {required} model(s)",
        )

    _, valid_ids = await _get_openrouter_catalog()
    invalid = find_invalid_model_ids(model_ids, valid_ids)
    if invalid:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid OpenRouter model ID(s): {', '.join(invalid)}",
        )

    if request.evaluation_mode == EvaluationMode.HINDSIGHT and request.cutoff_date:
        await _get_openrouter_catalog()
        created_by_id = {
            model.id: model.created
            for model in (_openrouter_models_cache.get("models") or [])
        }
        cutoff = date.fromisoformat(request.cutoff_date)
        if not is_hindsight_cutoff_allowed(
            cutoff,
            model_ids,
            created_by_id=created_by_id,
        ):
            earliest = earliest_allowed_hindsight_cutoff(
                model_ids,
                created_by_id=created_by_id,
            )
            detail = (
                "HindSight cutoff T must be after every selected model's release date "
                "to avoid training-data contamination."
            )
            if earliest is not None:
                detail += f" Earliest allowed date: {earliest.isoformat()}."
            raise HTTPException(status_code=400, detail=detail)
        window_days = request.hindsight_ground_truth_days or settings.hindsight_ground_truth_days
        if window_days < 1 or window_days > 3650:
            raise HTTPException(
                status_code=400,
                detail="HindSight evaluation window must be between 1 and 3650 days.",
            )

    if is_reconstruction_mode(request.input_mode):
        if not seed_papers:
            raise HTTPException(
                status_code=400,
                detail="At least one seed paper is required for reconstruction.",
            )
        judge_model_ids = request.judge_model_ids
        if judge_model_ids:
            invalid_judges = find_invalid_model_ids(judge_model_ids, valid_ids)
            if invalid_judges:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid judge model ID(s): {', '.join(invalid_judges)}",
                )
        if request.seed_csv_id:
            try:
                await asyncio.to_thread(resolve_csv_file, request.seed_csv_id, settings)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        for seed in seed_papers:
            try:
                resolve_seed_paper(seed)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except ArxivRateLimitError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        job = get_job_manager().start_run(
            seed_papers,
            models=model_ids,
            settings=settings,
            user_prompt=request.user_prompt,
            evaluation_mode=request.evaluation_mode,
            cutoff_date=request.cutoff_date,
            hindsight_ground_truth_days=request.hindsight_ground_truth_days,
            input_mode=request.input_mode,
            reconstruction_mode=request.reconstruction_mode,
            judge_model_ids=request.judge_model_ids,
            composer_seed_count=request.composer_seed_count,
            seed_paper_titles=request.seed_paper_titles,
            seed_csv_id=request.seed_csv_id,
            seed_csv_filename=request.seed_csv_filename,
            per_model_budget_usd=request.per_model_budget_usd,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return StartRunResponse(run_id=job.run_id, status=job.status)


@app.get("/api/runs", response_model=list[RunSummary])
async def list_runs() -> list[RunSummary]:
    return get_job_manager().list_job_summaries()


@app.get("/api/preferences/run-favorites", response_model=RunFavoritesResponse)
async def get_run_favorites() -> RunFavoritesResponse:
    favorites = get_job_manager().get_run_favorites()
    return RunFavoritesResponse(favorites=favorites)


@app.put("/api/preferences/run-favorites", response_model=RunFavoritesResponse)
async def set_run_favorites(request: RunFavoritesUpdate) -> RunFavoritesResponse:
    try:
        favorites = get_job_manager().set_run_favorites(request.favorites)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return RunFavoritesResponse(favorites=favorites)


@app.get("/api/runs/{run_id}", response_model=RunJob)
async def get_run(run_id: str, include_events: bool = True) -> RunJob:
    job = get_job_manager().get_job(run_id, include_events=include_events)
    if job is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return job


@app.get("/api/runs/{run_id}/seed-csv")
async def get_run_seed_csv(run_id: str) -> FileResponse:
    job = get_job_manager().get_job(run_id, include_events=False)
    if job is None:
        raise HTTPException(status_code=404, detail="Run not found")
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc

    run_dir = layout_run_dir(settings.log_output_dir, run_id)
    resolved = await asyncio.to_thread(resolve_run_csv_file, run_dir)
    if resolved is None and job.seed_csv_id:
        try:
            resolved = await asyncio.to_thread(resolve_csv_file, job.seed_csv_id, settings)
        except ValueError:
            resolved = None
    if resolved is None:
        raise HTTPException(status_code=404, detail="Seed CSV not found for this run")
    file_path, filename = resolved
    return FileResponse(
        path=file_path,
        filename=filename,
        media_type="text/csv; charset=utf-8",
        content_disposition_type="inline",
    )


@app.get("/api/runs/{run_id}/sessions/{session_id}/rounds", response_model=SessionRoundsResponse)
async def get_session_rounds(run_id: str, session_id: str) -> SessionRoundsResponse:
    rounds = get_job_manager().get_session_rounds(run_id, session_id)
    if rounds is None:
        raise HTTPException(status_code=404, detail="Session rounds not found")
    return SessionRoundsResponse(session_id=session_id, rounds=rounds)


@app.get("/api/runs/{run_id}/artifacts/{artifact_name}")
async def get_artifact(run_id: str, artifact_name: str) -> FileResponse:
    if ".." in artifact_name or "/" in artifact_name or "\\" in artifact_name:
        raise HTTPException(status_code=400, detail="Invalid artifact name")
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    base_dir = layout_artifacts_dir(settings.large_artifacts_output_dir, run_id).resolve()
    artifact_path = (base_dir / artifact_name).resolve()
    if not str(artifact_path).startswith(str(base_dir)):
        raise HTTPException(status_code=403, detail="Artifact path not allowed")
    if not artifact_path.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(artifact_path, media_type="application/json")


@app.post("/api/runs/{run_id}/continue", response_model=RunJob)
async def continue_run(
    run_id: str,
    request: ContinueRunRequest | None = None,
) -> RunJob:
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc
    manager = get_job_manager()
    try:
        return manager.continue_run(
            run_id,
            settings=settings,
            seed_overrides=(request.seed_overrides if request is not None else None),
            seed_refs=(request.seed_refs if request is not None else None),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/runs/{run_id}/skip-failed-seeds", response_model=RunJob)
async def skip_failed_seeds(
    run_id: str,
    request: SkipFailedSeedsRequest | None = None,
) -> RunJob:
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc
    manager = get_job_manager()
    try:
        return manager.skip_failed_seeds(
            run_id,
            seed_refs=(request.seed_refs if request is not None else None),
            settings=settings,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/runs/{run_id}/append-seeds", response_model=RunJob)
async def append_seed_papers(run_id: str, request: AppendSeedsRequest) -> RunJob:
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc
    manager = get_job_manager()
    try:
        return manager.append_seed_papers(run_id, request.seed_papers, settings=settings)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc



@app.post("/api/runs/{run_id}/approve-budget", response_model=RunJob)
async def approve_budget(run_id: str, request: ApproveBudgetRequest | None = None) -> RunJob:
    body = request or ApproveBudgetRequest()
    job = get_job_manager().approve_budget(
        run_id,
        model_id=body.model_id,
        raise_budget_by_usd=body.raise_budget_by_usd,
        set_budget_usd=body.set_budget_usd,
    )
    if job is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return job


@app.post("/api/runs/{run_id}/cancel", response_model=RunJob)
async def cancel_run(run_id: str) -> RunJob:
    job = get_job_manager().cancel_run(run_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return job


@app.post("/api/runs/{run_id}/derive-multi-agent", response_model=RunJob)
async def derive_multi_agent(run_id: str, request: DeriveMultiAgentRequest) -> RunJob:
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc

    _, valid_ids = await _get_openrouter_catalog()
    invalid_models = find_invalid_model_ids(request.models, valid_ids)
    if invalid_models:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid OpenRouter model ID(s): {', '.join(invalid_models)}",
        )
    invalid_judges = find_invalid_model_ids(request.judge_model_ids, valid_ids)
    if invalid_judges:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid judge model ID(s): {', '.join(invalid_judges)}",
        )

    manager = get_job_manager()
    try:
        return manager.derive_multi_agent_from_run(
            run_id,
            models=request.models or None,
            judge_model_ids=request.judge_model_ids or None,
            settings=settings,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/runs/{run_id}/append-judge", response_model=AppendJudgeResponse)
@app.post("/api/runs/{run_id}/append-models", response_model=AppendJudgeResponse)
async def append_models(run_id: str, request: AppendJudgeRequest) -> AppendJudgeResponse:
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc

    _, valid_ids = await _get_openrouter_catalog()
    invalid_judges = find_invalid_model_ids(request.judge_model_ids, valid_ids)
    if invalid_judges:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid judge model ID(s): {', '.join(invalid_judges)}",
        )
    invalid_ideas = find_invalid_model_ids(request.idea_model_ids, valid_ids)
    if invalid_ideas:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid idea model ID(s): {', '.join(invalid_ideas)}",
        )
    invalid_whitelist = find_invalid_model_ids(request.model_whitelist or [], valid_ids)
    if invalid_whitelist:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid whitelisted model ID(s): {', '.join(invalid_whitelist)}",
        )
    invalid_idea_judges = find_invalid_model_ids(
        request.idea_judge_model_ids or [],
        valid_ids,
    )
    if invalid_idea_judges:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid idea judge model ID(s): {', '.join(invalid_idea_judges)}",
        )

    manager = get_job_manager()
    try:
        return manager.append_judge(
            run_id,
            request.judge_model_ids,
            idea_model_ids=request.idea_model_ids,
            model_whitelist=request.model_whitelist,
            idea_judge_model_ids=request.idea_judge_model_ids,
            settings=settings,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.delete("/api/runs/{run_id}", status_code=204)
async def delete_run(run_id: str) -> None:
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Configuration error: {exc}") from exc
    try:
        get_job_manager().delete_run(run_id, settings=settings)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/runs/{run_id}/events")
async def stream_events(run_id: str) -> StreamingResponse:
    manager = get_job_manager()
    job = manager.get_job(run_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Run not found")

    async def event_generator():
        index = 0
        while True:
            delta = await asyncio.to_thread(manager.get_stream_delta, run_id, index)
            if delta is None:
                break
            for event in delta.events:
                payload = {
                    "index": index,
                    "event_type": event.event_type,
                    "timestamp": event.timestamp.isoformat(),
                    "payload": event.payload,
                    "status": delta.status.value,
                    "progress_message": delta.progress_message,
                    "step": manager._progress_message(event.event_type, event.payload),
                }
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                index += 1
            if delta.status in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}:
                final = {
                    "index": index,
                    "event_type": "stream_end",
                    "status": delta.status.value,
                    "progress_message": delta.progress_message,
                    "error": delta.error,
                    "has_result": delta.has_result,
                    "duration_seconds": delta.duration_seconds,
                }
                yield f"data: {json.dumps(final, ensure_ascii=False)}\n\n"
                break
            await asyncio.to_thread(manager.wait_for_event, run_id, index, 25.0)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
