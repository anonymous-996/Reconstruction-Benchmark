"""Job status models for web runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, computed_field, field_validator, model_validator

from ai_professor.models.enums import (
    EvaluationMode,
    HindSightSimilarityBackend,
    InputMode,
    ReconstructionMode,
    normalize_evaluation_mode,
    normalize_input_mode,
    normalize_reconstruction_mode,
)
from ai_professor.models.participants import (
    MIN_PARTICIPANTS,
    RECONSTRUCTION_MIN_PARTICIPANTS,
    min_participants_for_input_mode,
    normalize_model_id,
)
from ai_professor.models.schemas import PipelineResult


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    WAITING_BUDGET = "waiting_budget"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RunEvent(BaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)


class RunJob(BaseModel):
    run_id: str
    seed_paper: str
    seed_papers: list[str] = Field(default_factory=list)
    input_mode: InputMode = InputMode.GENERATION
    reconstruction_mode: ReconstructionMode = ReconstructionMode.DEFAULT
    source_run_id: str | None = None
    user_prompt: str | None = None
    seed_paper_id: str | None = None
    seed_paper_title: str | None = None
    seed_paper_titles: list[str] = Field(default_factory=list)
    seed_csv_id: str | None = None
    seed_csv_filename: str | None = None
    selected_models: list[str] = Field(default_factory=list)
    per_model_budget_usd: float = 1.0
    model_spend: dict[str, Any] | None = None
    evaluation_mode: EvaluationMode = EvaluationMode.DEFAULT
    cutoff_date: str | None = None
    hindsight_ground_truth_days: int | None = None
    status: RunStatus = RunStatus.QUEUED
    progress_message: str = "Queued"
    events: list[RunEvent] = Field(default_factory=list)
    result: PipelineResult | None = None
    results: list[PipelineResult] = Field(default_factory=list)
    error: str | None = None
    continuable: bool = False
    retryable_failed_seeds: list["FailedSeedInfo"] = Field(default_factory=list)
    judge_position_bias: bool | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None

    @field_validator("input_mode", mode="before")
    @classmethod
    def _normalize_input_mode(cls, value: object) -> InputMode:
        if value is None:
            return InputMode.GENERATION
        return normalize_input_mode(str(value))

    @field_validator("reconstruction_mode", mode="before")
    @classmethod
    def _normalize_reconstruction_mode(cls, value: object) -> ReconstructionMode:
        return normalize_reconstruction_mode(value)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def duration_seconds(self) -> float | None:
        if self.result and self.result.duration_seconds is not None:
            return self.result.duration_seconds
        if self.results:
            total = sum(
                item.duration_seconds or 0.0
                for item in self.results
                if item.duration_seconds is not None
            )
            if total > 0:
                return total
        end = self.completed_at or (
            self.updated_at
            if self.status in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}
            else None
        )
        if end is None:
            return None
        return (end - self.created_at).total_seconds()


@dataclass
class RunStreamDelta:
    """Incremental SSE snapshot for a run.

    Carries only the events appended since the caller's last index plus scalar
    status fields, so the streaming endpoint never has to deep-copy the entire
    job (all historical events and ``PipelineResult`` payloads) on every poll.
    """

    events: list[RunEvent] = field(default_factory=list)
    total_events: int = 0
    status: RunStatus = RunStatus.QUEUED
    progress_message: str = ""
    error: str | None = None
    has_result: bool = False
    duration_seconds: float | None = None


class RunSummary(BaseModel):
    """Lightweight run metadata for history sidebar (no events/results)."""

    run_id: str
    seed_paper: str
    seed_papers: list[str] = Field(default_factory=list)
    seed_paper_id: str | None = None
    seed_paper_title: str | None = None
    seed_paper_titles: list[str] = Field(default_factory=list)
    status: RunStatus
    progress_message: str = ""
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None
    paper_count: int = 1
    continuable: bool = False
    retryable_failed_seeds: list["FailedSeedInfo"] = Field(default_factory=list)
    judge_position_bias: bool | None = None
    input_mode: InputMode = InputMode.GENERATION
    reconstruction_mode: ReconstructionMode = ReconstructionMode.DEFAULT
    evaluation_mode: EvaluationMode = EvaluationMode.DEFAULT
    research_field: str | None = None

    @field_validator("input_mode", mode="before")
    @classmethod
    def _normalize_summary_input_mode(cls, value: object) -> InputMode:
        if value is None:
            return InputMode.GENERATION
        return normalize_input_mode(str(value))

    @field_validator("reconstruction_mode", mode="before")
    @classmethod
    def _normalize_summary_reconstruction_mode(cls, value: object) -> ReconstructionMode:
        return normalize_reconstruction_mode(value)

    @field_validator("evaluation_mode", mode="before")
    @classmethod
    def _normalize_summary_evaluation_mode(cls, value: object) -> EvaluationMode:
        try:
            return normalize_evaluation_mode(value if value is None else str(value))
        except ValueError:
            return EvaluationMode.DEFAULT


class SessionRoundsResponse(BaseModel):
    session_id: str
    rounds: list[dict[str, Any]] = Field(default_factory=list)


class StartRunRequest(BaseModel):
    input_mode: InputMode = InputMode.GENERATION
    reconstruction_mode: ReconstructionMode = ReconstructionMode.DEFAULT
    seed_paper: str | None = Field(
        default=None,
        examples=[
            "arxiv:2605.28440",
            "https://arxiv.org/abs/2605.28440",
            "AdaDPO: Self-Adaptive Direct Preference Optimization",
        ],
    )
    seed_papers: list[str] | None = Field(default=None)
    user_prompt: str | None = Field(
        default=None,
        examples=[
            "Using the Ag-Pd-C-H-O potential from this paper, what valuable problems could it help solve?",
        ],
    )
    models: list[str] = Field(default_factory=list)
    per_model_budget_usd: float | None = Field(
        default=None,
        ge=0.0,
        description="USD budget per model for this run. Defaults to server setting (usually $1).",
    )
    evaluation_mode: EvaluationMode = EvaluationMode.DEFAULT
    cutoff_date: str | None = Field(
        default=None,
        examples=["2023-06-01"],
        description="Temporal cutoff T for HindSight mode (literature before T, evaluation after T).",
    )
    hindsight_ground_truth_days: int | None = Field(
        default=None,
        ge=1,
        le=3650,
        description="Post-T evaluation window length in days for HindSight mode.",
    )
    judge_model_ids: list[str] | None = Field(
        default=None,
        description="OpenRouter model IDs used to judge reconstruction benchmark cases.",
    )
    composer_seed_count: int | None = Field(
        default=None,
        ge=1,
        description="How many seed papers were listed in the composer when the run was launched.",
    )
    seed_paper_titles: list[str] | None = Field(
        default=None,
        description="Pre-resolved seed paper titles; skips blocking resolution when length matches seed_papers.",
    )
    seed_csv_id: str | None = Field(
        default=None,
        description="Uploaded CSV id used to populate reconstruction seed titles.",
    )
    seed_csv_filename: str | None = Field(
        default=None,
        description="Original uploaded CSV filename for display in run metadata.",
    )

    @field_validator("input_mode", mode="before")
    @classmethod
    def _normalize_input_mode(cls, value: object) -> InputMode:
        if value is None:
            return InputMode.GENERATION
        return normalize_input_mode(str(value))

    @field_validator("reconstruction_mode", mode="before")
    @classmethod
    def _normalize_reconstruction_mode(cls, value: object) -> ReconstructionMode:
        return normalize_reconstruction_mode(value)

    @model_validator(mode="after")
    def normalize_seed_papers(self) -> StartRunRequest:
        if self.input_mode == InputMode.RECONSTRUCTION:
            papers: list[str] = []
            if self.seed_papers:
                papers = [paper.strip() for paper in self.seed_papers if paper and paper.strip()]
            elif self.seed_paper and self.seed_paper.strip():
                papers = [self.seed_paper.strip()]
            if not papers:
                raise ValueError("At least one seed paper is required for reconstruction")
            self.seed_papers = papers
            self.seed_paper = papers[0]
            if self.evaluation_mode != EvaluationMode.DEFAULT:
                raise ValueError("Evaluation mode is only supported for generation runs")
            if self.cutoff_date or self.hindsight_ground_truth_days:
                raise ValueError("HindSight settings are only supported for generation runs")
            if self.reconstruction_mode == ReconstructionMode.MULTI_AGENT:
                required = min_participants_for_input_mode(
                    self.input_mode,
                    reconstruction_mode=self.reconstruction_mode,
                )
                if len(self.models) < required:
                    raise ValueError(
                        f"Multi-agent reconstruction requires at least {required} models"
                    )
            if self.judge_model_ids is not None:
                cleaned_judges = [
                    normalize_model_id(model_id)
                    for model_id in self.judge_model_ids
                    if model_id and normalize_model_id(model_id)
                ]
                if not cleaned_judges:
                    raise ValueError("judge_model_ids must include at least one valid model")
                self.judge_model_ids = cleaned_judges
        else:
            self.reconstruction_mode = ReconstructionMode.DEFAULT
            papers: list[str] = []
            if self.seed_papers:
                papers = [paper.strip() for paper in self.seed_papers if paper and paper.strip()]
            elif self.seed_paper and self.seed_paper.strip():
                papers = [self.seed_paper.strip()]
            if not papers:
                raise ValueError("At least one seed paper is required")
            self.seed_papers = papers
            self.seed_paper = papers[0]
        if self.user_prompt is not None:
            cleaned = self.user_prompt.strip()
            self.user_prompt = cleaned or None
        if self.evaluation_mode == EvaluationMode.HINDSIGHT and not self.cutoff_date:
            raise ValueError("cutoff_date is required when evaluation_mode is hindsight")
        if self.cutoff_date is not None:
            self.cutoff_date = self.cutoff_date.strip() or None
        if self.seed_csv_id is not None:
            cleaned_id = self.seed_csv_id.strip()
            self.seed_csv_id = cleaned_id or None
        if self.seed_csv_filename is not None:
            cleaned_name = Path(self.seed_csv_filename).name.strip()
            self.seed_csv_filename = cleaned_name or None
        return self

    @field_validator("models")
    @classmethod
    def validate_models(cls, value: list[str]) -> list[str]:
        cleaned = [
            normalize_model_id(model_id)
            for model_id in value
            if model_id and normalize_model_id(model_id)
        ]
        return cleaned

    @model_validator(mode="after")
    def validate_models_for_mode(self) -> StartRunRequest:
        if not self.models:
            return self
        required = min_participants_for_input_mode(self.input_mode)
        if len(self.models) < required:
            raise ValueError(f"Select at least {required} model(s)")
        return self


class StartRunResponse(BaseModel):
    run_id: str
    status: RunStatus


class UploadPaperResponse(BaseModel):
    paper_ref: str
    title: str
    filename: str
    file_size: int | None = None


class ConfigResponse(BaseModel):
    default_models: list[str]
    min_models: int = MIN_PARTICIPANTS
    reconstruction_min_models: int = RECONSTRUCTION_MIN_PARTICIPANTS
    reconstruction_default_models: list[str] = Field(default_factory=list)
    reconstruction_best_models: list[str] = Field(default_factory=list)
    generation_best_models: list[str] = Field(default_factory=list)
    max_debate_rounds: int
    evidence_search_max_results: int
    evidence_similarity_backend: HindSightSimilarityBackend = HindSightSimilarityBackend.KEYWORD
    semantic_scholar_enabled: bool
    default_evaluation_mode: EvaluationMode = EvaluationMode.DEFAULT
    hindsight_ground_truth_days: int
    hindsight_similarity_backend: HindSightSimilarityBackend = HindSightSimilarityBackend.SPECTER2
    hindsight_similarity_threshold: float = 0.9
    reconstruction_judge_model: str = ""
    default_per_model_budget_usd: float = 1.0


class CsvImportResponse(BaseModel):
    titles: list[str] = Field(default_factory=list)
    count: int = 0
    csv_id: str | None = None
    filename: str | None = None


class ResolveSeedPapersRequest(BaseModel):
    seed_papers: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_seed_papers(self) -> ResolveSeedPapersRequest:
        cleaned = [paper.strip() for paper in self.seed_papers if paper and paper.strip()]
        if not cleaned:
            raise ValueError("At least one seed paper is required")
        self.seed_papers = cleaned
        return self


class SeedPrecheckResult(BaseModel):
    seed_ref: str
    index: int = 0
    ready: bool = False
    resolved: bool = False
    has_doi: bool = False
    doi: str | None = None
    paper_id: str | None = None
    title: str | None = None
    online_ref_count: int = 0
    step_a_visible_count: int = 0
    step_a_cutoff: str | None = None
    min_required: int = 3
    issues: list[str] = Field(default_factory=list)
    suggestion: str | None = None


class SeedPrecheckSummary(BaseModel):
    total: int
    ready_count: int
    failed_count: int
    all_ready: bool
    ready_ratio: float = 0.0
    launch_ready: bool = False
    min_ready_ratio: float = 0.7
    results: list[SeedPrecheckResult] = Field(default_factory=list)


class PrecheckSeedPapersRequest(BaseModel):
    seed_papers: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_seed_papers(self) -> PrecheckSeedPapersRequest:
        cleaned = [paper.strip() for paper in self.seed_papers if paper and paper.strip()]
        if not cleaned:
            raise ValueError("At least one seed paper is required")
        self.seed_papers = cleaned
        return self


class DeriveMultiAgentRequest(BaseModel):
    """Create a Multi-agent reconstruction run that freezes refs from a Default run."""

    models: list[str] = Field(default_factory=list)
    judge_model_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _normalize_models(self) -> DeriveMultiAgentRequest:
        model_ids: list[str] = []
        for value in self.models:
            model_id = normalize_model_id(str(value or ""))
            if model_id and model_id not in model_ids:
                model_ids.append(model_id)
        self.models = model_ids

        judge_ids: list[str] = []
        for value in self.judge_model_ids:
            model_id = normalize_model_id(str(value or ""))
            if model_id and model_id not in judge_ids:
                judge_ids.append(model_id)
        self.judge_model_ids = judge_ids
        return self


class AppendJudgeRequest(BaseModel):
    """Append judges and/or idea (proposer) models to a completed reconstruction run."""

    judge_model_id: str | None = None
    judge_model_ids: list[str] = Field(default_factory=list)
    idea_model_ids: list[str] = Field(default_factory=list)
    model_whitelist: list[str] | None = Field(
        default=None,
        description=(
            "Existing models eligible for this append operation: appended judges only "
            "score cases proposed by these models, and appended ideas are only scored "
            "by judges in this list."
        ),
    )
    idea_judge_model_ids: list[str] | None = Field(
        default=None,
        description=(
            "Existing/new judge models that may evaluate appended idea models. "
            "None preserves the legacy behavior of using every available judge."
        ),
    )

    @model_validator(mode="after")
    def _normalize_models(self) -> AppendJudgeRequest:
        raw_judge_ids = [*self.judge_model_ids]
        if self.judge_model_id:
            raw_judge_ids.insert(0, self.judge_model_id)
        judge_ids: list[str] = []
        for value in raw_judge_ids:
            model_id = normalize_model_id(str(value or ""))
            if model_id and model_id not in judge_ids:
                judge_ids.append(model_id)

        idea_ids: list[str] = []
        for value in self.idea_model_ids:
            model_id = normalize_model_id(str(value or ""))
            if model_id and model_id not in idea_ids:
                idea_ids.append(model_id)

        model_whitelist: list[str] | None = None
        if self.model_whitelist is not None:
            model_whitelist = []
            for value in self.model_whitelist:
                model_id = normalize_model_id(str(value or ""))
                if model_id and model_id not in model_whitelist:
                    model_whitelist.append(model_id)
            if not model_whitelist:
                raise ValueError("model_whitelist must include at least one model")

        idea_judge_ids: list[str] | None = None
        if self.idea_judge_model_ids is not None:
            idea_judge_ids = []
            for value in self.idea_judge_model_ids:
                model_id = normalize_model_id(str(value or ""))
                if model_id and model_id not in idea_judge_ids:
                    idea_judge_ids.append(model_id)
            if idea_ids and not idea_judge_ids:
                raise ValueError(
                    "idea_judge_model_ids must include at least one judge "
                    "when appending idea models"
                )

        if not judge_ids and not idea_ids:
            raise ValueError("At least one judge_model_id or idea_model_id is required")
        self.judge_model_ids = judge_ids
        self.judge_model_id = judge_ids[0] if judge_ids else None
        self.idea_model_ids = idea_ids
        self.model_whitelist = model_whitelist
        self.idea_judge_model_ids = idea_judge_ids
        return self


class AppendJudgeResponse(BaseModel):
    run_id: str
    status: RunStatus
    judge_model_id: str | None = None
    judge_model_ids: list[str] = Field(default_factory=list)
    idea_model_ids: list[str] = Field(default_factory=list)
    model_whitelist: list[str] | None = None
    judged_count: int = 0
    idea_count: int = 0


class FailedSeedInfo(BaseModel):
    paper_index: int
    seed_paper_ref: str
    error: str


class ContinueRunRequest(BaseModel):
    seed_overrides: dict[str, str] = Field(
        default_factory=dict,
        description="Map original seed refs to replacement refs (e.g. uploaded local: IDs).",
    )
    seed_refs: list[str] | None = Field(
        default=None,
        description="Retry only these failed seed refs (subset of failed seeds).",
    )

    @field_validator("seed_overrides", mode="before")
    @classmethod
    def _normalize_seed_overrides(cls, value: object) -> dict[str, str]:
        if not isinstance(value, dict):
            return {}
        cleaned: dict[str, str] = {}
        for key, item in value.items():
            source = str(key or "").strip()
            target = str(item or "").strip()
            if source and target:
                cleaned[source] = target
        return cleaned

    @field_validator("seed_refs", mode="before")
    @classmethod
    def _normalize_seed_refs(cls, value: object) -> list[str] | None:
        if value is None:
            return None
        if not isinstance(value, list):
            return None
        cleaned = [str(item).strip() for item in value if str(item).strip()]
        return cleaned or None


class SkipFailedSeedsRequest(BaseModel):
    seed_refs: list[str] | None = Field(
        default=None,
        description="Skip these failed seed refs. Omit to skip all currently failed seeds.",
    )

    @field_validator("seed_refs", mode="before")
    @classmethod
    def _normalize_seed_refs(cls, value: object) -> list[str] | None:
        if value is None:
            return None
        if not isinstance(value, list):
            return None
        cleaned = [str(item).strip() for item in value if str(item).strip()]
        return cleaned or None


class AppendSeedsRequest(BaseModel):
    seed_papers: list[str] = Field(
        default_factory=list,
        description="New seed paper titles, DOIs, URLs, or arXiv IDs to add to a completed benchmark run.",
    )

    @model_validator(mode="after")
    def _normalize_seed_papers(self) -> AppendSeedsRequest:
        cleaned = [paper.strip() for paper in self.seed_papers if paper and paper.strip()]
        if not cleaned:
            raise ValueError("At least one seed paper is required")
        self.seed_papers = cleaned
        return self


class OpenRouterModelInfo(BaseModel):
    id: str
    name: str | None = None
    description: str | None = None
    context_length: int | None = None
    pricing: dict[str, Any] | None = None
    created: int | None = None
    release_date: str | None = None


class OpenRouterModelsResponse(BaseModel):
    models: list[OpenRouterModelInfo]


class RunFavoritesResponse(BaseModel):
    favorites: list[str] = Field(default_factory=list)


class RunFavoritesUpdate(BaseModel):
    favorites: list[str] = Field(default_factory=list)


class ApproveBudgetRequest(BaseModel):
    """Resume a run paused for exceeding a per-model token budget."""

    model_id: str | None = Field(
        default=None,
        description="Model that exceeded budget; defaults to the waiting model.",
    )
    raise_budget_by_usd: float | None = Field(
        default=None,
        ge=0.0,
        description="Increase that model's budget by this amount (default: original per-model budget).",
    )
    set_budget_usd: float | None = Field(
        default=None,
        ge=0.0,
        description="Set an absolute budget for the model instead of raising by a delta.",
    )
