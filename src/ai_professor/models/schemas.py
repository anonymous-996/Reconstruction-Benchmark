"""Pydantic schemas for pipeline data."""

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from ai_professor.models.enums import (
    EvaluationMode,
    EvaluationVerdict,
    GateVote,
    ImportanceLevel,
    InputMode,
    ReconstructionMode,
    normalize_evaluation_verdict,
    normalize_input_mode,
    normalize_reconstruction_mode,
)


class PaperRecord(BaseModel):
    paper_id: str
    title: str
    abstract: str
    authors: list[str] = Field(default_factory=list)
    published: str | None = None
    url: str | None = None
    source: str
    relevance_score: float = 0.0
    citation_count: int | None = None
    venue: str | None = None


class ReferenceEntry(BaseModel):
    raw: str
    anonymous_id: str = ""
    resolved: PaperRecord | None = None
    resolution_error: str | None = None


class ReferenceContext(BaseModel):
    target_paper: PaperRecord | None = None
    references: list[ReferenceEntry] = Field(default_factory=list)
    step_a_cutoff: str | None = None

    @property
    def resolved_papers(self) -> list[PaperRecord]:
        papers: list[PaperRecord] = []
        seen: set[str] = set()
        for entry in self.references:
            if entry.resolved is None:
                continue
            if entry.resolved.paper_id in seen:
                continue
            seen.add(entry.resolved.paper_id)
            papers.append(entry.resolved)
        return papers


class XPost(BaseModel):
    """One post in an X (Twitter) thread."""

    index: int
    text: str
    role: str  # context | idea | why_how


class XThread(BaseModel):
    """Faithful 3-post X thread rendered from a gate-passing research idea."""

    posts: list[XPost] = Field(default_factory=list)
    character_counts: list[int] = Field(default_factory=list)
    char_limit: int = 280


class ResearchIdea(BaseModel):
    title: str
    summary: str
    problem_gap: str
    proposed_approach: str
    key_dependencies: list[str] = Field(default_factory=list)
    expected_contribution: str
    revision: int = 0

    @model_validator(mode="before")
    @classmethod
    def _coerce_missing_llm_fields(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        aliases = {
            "problem_gap": ("problem", "gap", "research_gap", "problem_statement"),
            "proposed_approach": ("approach", "method"),
            "expected_contribution": ("contribution", "expected_impact"),
        }
        for field, alt_keys in aliases.items():
            if str(data.get(field) or "").strip():
                continue
            for alt in alt_keys:
                alt_value = str(data.get(alt) or "").strip()
                if alt_value:
                    data[field] = alt_value
                    break
        summary = str(data.get("summary") or "").strip()
        title = str(data.get("title") or "").strip()
        if not summary:
            summary = title
            data["summary"] = summary
        if not title:
            data["title"] = summary[:120] if summary else "Untitled hypothesis"
        for field in ("problem_gap", "proposed_approach", "expected_contribution"):
            if not str(data.get(field) or "").strip():
                data[field] = summary
        return data

    @field_validator("key_dependencies", mode="before")
    @classmethod
    def _normalize_key_dependencies(cls, value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        normalized: list[str] = []
        for item in value:
            if isinstance(item, str):
                normalized.append(item)
            elif isinstance(item, dict):
                name = str(item.get("name") or item.get("dependency") or "").strip()
                horizon = str(item.get("horizon") or "").strip()
                if name and horizon:
                    normalized.append(f"{name} ({horizon})")
                elif name:
                    normalized.append(name)
            elif item is not None:
                normalized.append(str(item))
        return normalized


class PlausibleIdea(ResearchIdea):
    support_refs: list[str] = Field(default_factory=list)
    plausibility: str = "medium"
    unsupported_claims: list[str] = Field(default_factory=list)
    # Multi-agent reconstruction: which model originally produced this hypothesis.
    origin_proposer: str | None = None
    origin_proposer_model_id: str | None = None

    @field_validator("support_refs", mode="before")
    @classmethod
    def _normalize_support_refs(cls, value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        normalized: list[str] = []
        for item in value:
            if isinstance(item, str):
                stripped = item.strip()
                if stripped:
                    normalized.append(stripped)
            elif isinstance(item, list):
                normalized.extend(cls._normalize_support_refs(item))
            elif item is not None:
                text = str(item).strip()
                if text:
                    normalized.append(text)
        return normalized


class ReconstructionResult(BaseModel):
    hypotheses: list[PlausibleIdea] = Field(default_factory=list)
    selected_proxy: PlausibleIdea | None = None
    selection_rationale: str = ""


class BlindReconstructionScore(BaseModel):
    hypothesis_scores: list[dict[str, float | str]] = Field(default_factory=list)
    best_hypothesis_id: str | None = None
    best_score: float = 0.0
    cosine_hypothesis_scores: list[dict[str, float | str]] = Field(default_factory=list)
    best_cosine_hypothesis_id: str | None = None
    best_cosine_score: float = 0.0
    cosine_similarity_backend: str | None = None


class ReconstructionJudgeDimensions(BaseModel):
    problem: str = "miss"
    method: str = "miss"
    contribution: str = "miss"


class ReconstructionHypothesisVerdict(BaseModel):
    hypothesis_id: str
    matched: bool = False
    rationale: str = ""


class ReconstructionJudgeVerdict(BaseModel):
    judge_slot: str
    judge_model_id: str
    verdict: str = "no_match"
    matched_hypothesis_id: str | None = None
    hypothesis_verdicts: list[ReconstructionHypothesisVerdict] = Field(default_factory=list)
    dimensions: ReconstructionJudgeDimensions = Field(default_factory=ReconstructionJudgeDimensions)
    rationale: str = ""


class ReconstructionBenchmarkCase(BaseModel):
    proposer: str
    proposer_model_id: str
    reconstruction: ReconstructionResult
    verdicts: list[ReconstructionJudgeVerdict] = Field(default_factory=list)
    match_rate: float = 0.0
    match_count: int = 0
    reconstruction_mode: ReconstructionMode = ReconstructionMode.DEFAULT
    # Aligned with reconstruction.hypotheses; used for Multi-agent Judge COI.
    hypothesis_origin_model_ids: list[str] = Field(default_factory=list)


class ReconstructionModelStats(BaseModel):
    proposer: str
    proposer_model_id: str
    paper_count: int = 0
    match_rate: float = 0.0


class ReconstructionJudgeStats(BaseModel):
    judge_model_id: str
    judge_slot: str = "judge"
    per_model: list[ReconstructionModelStats] = Field(default_factory=list)


class ReconstructionBenchmarkSummary(BaseModel):
    judge_model_ids: list[str] = Field(default_factory=list)
    total_papers: int = 0
    total_cases: int = 0
    per_model: list[ReconstructionModelStats] = Field(default_factory=list)
    per_judge: list[ReconstructionJudgeStats] = Field(default_factory=list)


class NoveltyAssessment(BaseModel):
    # Missing/empty LLM payloads default to fail (not pass) so defaulted ≠ explicit pass.
    verdict: EvaluationVerdict = EvaluationVerdict.FAIL
    covered_aspects: list[str] = Field(default_factory=list)
    residual_delta: list[str] = Field(default_factory=list)
    rationale: str = ""
    evidence_paper_ids: list[str] = Field(default_factory=list)

    @field_validator("verdict", mode="before")
    @classmethod
    def _normalize_verdict(cls, value: object) -> EvaluationVerdict:
        return normalize_evaluation_verdict(value)


class FeasibilityAssessment(BaseModel):
    # Missing/empty LLM payloads default to fail (not pass) so defaulted ≠ explicit pass.
    verdict: EvaluationVerdict = EvaluationVerdict.FAIL
    ready_building_blocks: list[str] = Field(default_factory=list)
    missing_building_blocks: list[str] = Field(default_factory=list)
    rationale: str = ""
    evidence_paper_ids: list[str] = Field(default_factory=list)

    @field_validator("verdict", mode="before")
    @classmethod
    def _normalize_verdict(cls, value: object) -> EvaluationVerdict:
        return normalize_evaluation_verdict(value)


class ImportanceAssessment(BaseModel):
    level: ImportanceLevel = ImportanceLevel.LOW
    pain_points: list[str] = Field(default_factory=list)
    downstream_benefits: list[str] = Field(default_factory=list)
    rationale: str = ""
    evidence_paper_ids: list[str] = Field(default_factory=list)

    @field_validator("level", mode="before")
    @classmethod
    def _normalize_level(cls, value: object) -> ImportanceLevel:
        if value is None or value == "":
            return ImportanceLevel.LOW
        text = str(value).strip().lower()
        if text in {"high", "medium", "low"}:
            return ImportanceLevel(text)
        return ImportanceLevel.LOW


class ReviewerRoundReport(BaseModel):
    reviewer: str
    novelty: NoveltyAssessment
    feasibility: FeasibilityAssessment
    importance: ImportanceAssessment


class DefenseReport(BaseModel):
    accepted_critiques: list[str] = Field(default_factory=list)
    rebuttals: list[str] = Field(default_factory=list)
    revised_idea: ResearchIdea | None = None


class GateBallot(BaseModel):
    reviewer: str
    novelty_vote: GateVote
    feasibility_vote: GateVote
    rationale: str


class HindsightMatch(BaseModel):
    paper_id: str
    title: str
    abstract: str | None = None
    url: str | None = None
    similarity: float
    impact_score: float
    citation_count: int | None = None
    venue: str | None = None
    published: str | None = None


class HindsightAssessment(BaseModel):
    score: float
    match_count: int
    top_matches: list[HindsightMatch] = Field(default_factory=list)
    detected_domain: str | None = None


class DebateRoundRecord(BaseModel):
    round_index: int
    idea_snapshot: ResearchIdea
    search_evidence: list[PaperRecord]
    reviewer_reports: list[ReviewerRoundReport]
    defense: DefenseReport | None = None
    early_stop: bool = False


class IdeaSessionResult(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid4()))
    proposer: str
    reviewers: list[str]
    seed_paper_id: str
    initial_idea: ResearchIdea
    final_idea: ResearchIdea
    rounds: list[DebateRoundRecord]
    gate_ballots: list[GateBallot]
    passed_gate: bool
    aggregate_importance: ImportanceLevel
    rejected_reason: str | None = None
    hindsight: HindsightAssessment | None = None


class TournamentBallot(BaseModel):
    judge: str
    candidate_a_session_id: str
    candidate_b_session_id: str
    winner_session_id: str
    rationale: str
    presentation_order: str = "A/B"
    position_bias: bool = False


class TournamentMatchResult(BaseModel):
    match_id: str = Field(default_factory=lambda: str(uuid4()))
    candidate_a_session_id: str
    candidate_b_session_id: str
    winner_session_id: str | None = None
    is_draw: bool = False
    rationale: str
    search_evidence: list[PaperRecord] = Field(default_factory=list)
    round_index: int | None = None
    recused_proposers: list[str] = Field(default_factory=list)
    recused_judge: str | None = None
    ballots: list[TournamentBallot] = Field(default_factory=list)
    match_points: dict[str, float] = Field(default_factory=dict)
    debias_match_points: dict[str, float] = Field(default_factory=dict)


class PipelineResult(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None
    duration_seconds: float | None = None
    seed_paper_id: str
    seed_paper_title: str = ""
    seed_paper_abstract: str = ""
    seed_query: str = ""
    input_mode: InputMode = InputMode.GENERATION
    reconstruction_mode: ReconstructionMode = ReconstructionMode.DEFAULT
    reconstruction: ReconstructionResult | None = None
    blind_reconstruction_score: BlindReconstructionScore | None = None
    benchmark_ground_truth: ResearchIdea | None = None
    benchmark_cases: list[ReconstructionBenchmarkCase] = Field(default_factory=list)
    benchmark_summary: ReconstructionBenchmarkSummary | None = None
    reference_count: int = 0
    reference_context: ReferenceContext | None = None
    participants: dict[str, str] = Field(default_factory=dict)
    sessions: list[IdeaSessionResult]
    candidate_pool: list[str]
    tournament_matches: list[TournamentMatchResult]
    winner_session_id: str | None = None
    evaluation_mode: EvaluationMode = EvaluationMode.DEFAULT
    cutoff_date: str | None = None
    hindsight_ground_truth_days: int | None = None
    x_thread: XThread | None = None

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


class AuditEvent(BaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    run_id: str
    event_type: str
    payload: dict[str, Any]
