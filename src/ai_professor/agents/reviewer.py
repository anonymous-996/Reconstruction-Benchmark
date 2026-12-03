"""Reviewer agent."""

from __future__ import annotations

from ai_professor.agents.prompts import REVIEWER_SYSTEM, RECONSTRUCTION_REVIEWER_SYSTEM
from ai_professor.llm.openrouter import OpenRouterClient
from ai_professor.models.enums import EvaluationVerdict, GateVote, ImportanceLevel
from ai_professor.models.schemas import (
    FeasibilityAssessment,
    GateBallot,
    ImportanceAssessment,
    NoveltyAssessment,
    ResearchIdea,
    ReviewerRoundReport,
)
from ai_professor.search.agent import SearchAgent
from ai_professor.search.paper_identity import dedupe_paper_ids


def _assessment_payload(value: object) -> dict:
    """Normalize LLM assessment blobs so schema defaults apply for omitted/null fields."""
    if not isinstance(value, dict):
        return {}
    return {k: v for k, v in value.items() if v is not None}







class ReviewerAgent:
    def __init__(self, llm: OpenRouterClient, model_id: str, slot: str) -> None:
        self._llm = llm
        self._model_id = model_id
        self.slot = slot

    def review_reconstruction_fit(
        self,
        idea: ResearchIdea,
        reference_block: str,
    ) -> ReviewerRoundReport:
        """Refs-only reconstruction review (no external novelty/feasibility search)."""
        prompt = f"""Anonymous reference corpus (ONLY evidence allowed):
{reference_block}

Hypothesis under review:
{idea.model_dump_json(indent=2)}

Task:
Critique this hypothesis as a candidate reconstruction of the latent paper idea implied by the references.
Do NOT invent citations beyond the supplied anonymous ref IDs.

Return JSON:
{{
  "novelty": {{
    "verdict": "pass" | "fail",
    "covered_aspects": ["aspects of the ref landscape this hypothesis captures"],
    "residual_delta": ["missing or weakly grounded aspects relative to the refs"],
    "rationale": "how well the hypothesis fits the implied contribution from the refs",
    "evidence_paper_ids": ["ref-001", "..."]
  }},
  "feasibility": {{
    "verdict": "pass" | "fail",
    "ready_building_blocks": ["claims clearly supported by supplied refs"],
    "missing_building_blocks": ["unsupported or speculative claims"],
    "rationale": "whether claims are grounded in the given refs",
    "evidence_paper_ids": ["ref-001", "..."]
  }},
  "importance": {{
    "level": "high" | "medium" | "low",
    "pain_points": ["critiques / revision suggestions"],
    "downstream_benefits": ["suggested strengthenings grounded in refs"],
    "rationale": "overall fit quality to the reference landscape",
    "evidence_paper_ids": ["ref-001", "..."]
  }}
}}

Evaluation semantics for reconstruction (NOT generation novelty gating):
- novelty.verdict "pass": hypothesis is a plausible fit to the ref-implied contribution.
- novelty.verdict "fail": poorly aligned with the refs / misses the implied core gap.
- feasibility.verdict "pass": key claims are adequately grounded in supplied refs.
- feasibility.verdict "fail": largely unsupported by the given refs.
- importance.level: high/medium/low fit quality to the reference landscape.
Prefer "pass" when uncertain; do not fail merely because the idea seems close to a real paper."""
        data = self._llm.chat_json(
            self._model_id,
            RECONSTRUCTION_REVIEWER_SYSTEM,
            prompt,
            stream_meta={
                "model": self.slot,
                "phase": "reconstruction_review",
                "label": f"Reconstruction review ({self.slot})",
            },
        )
        report = ReviewerRoundReport(
            reviewer=self.slot,
            novelty=NoveltyAssessment.model_validate(_assessment_payload(data.get("novelty"))),
            feasibility=FeasibilityAssessment.model_validate(
                _assessment_payload(data.get("feasibility"))
            ),
            importance=ImportanceAssessment.model_validate(
                _assessment_payload(data.get("importance"))
            ),
        )
        return self._dedupe_report_evidence(report)

    def review_round(
        self,
        idea: ResearchIdea,
        novelty_evidence: list,
        feasibility_evidence: list,
        importance_evidence: list,
    ) -> ReviewerRoundReport:
        prompt = f"""Research idea:
{idea.model_dump_json(indent=2)}

Novelty evidence (closest prior work):
{SearchAgent.format_evidence_block(novelty_evidence)}

Feasibility evidence (building blocks):
{SearchAgent.format_evidence_block(feasibility_evidence)}

Importance evidence (field pain points):
{SearchAgent.format_evidence_block(importance_evidence)}

Return JSON:
{{
  "novelty": {{
    "verdict": "pass" | "fail",
    "covered_aspects": ["..."],
    "residual_delta": ["..."],
    "rationale": "...",
    "evidence_paper_ids": ["arxiv:...", "..."]
  }},
  "feasibility": {{
    "verdict": "pass" | "fail",
    "ready_building_blocks": ["..."],
    "missing_building_blocks": ["..."],
    "rationale": "...",
    "evidence_paper_ids": ["..."]
  }},
  "importance": {{
    "level": "high" | "medium" | "low",
    "pain_points": ["..."],
    "downstream_benefits": ["..."],
    "rationale": "...",
    "evidence_paper_ids": ["..."]
  }}
}}

Evaluation semantics (use "pass" / "fail" only):

Use distinct paper ids only — never cite multiple ids for the same underlying paper (e.g. different arXiv versions or a DOI mirror of the same arXiv preprint). Copy ids exactly from the evidence blocks above.

Novelty evaluation — residual judgment, not binary uniqueness:
- "fail": residual delta is too small or trivial (too close / pseudo-novelty) → not passed.
- "pass": residual delta is substantial and valuable → passed.

Feasibility evaluation — are the building blocks ready across time horizons:
- Short term (3–6 months): methods, datasets, tools needed for the first executable milestone.
- Medium term (1–2 years): dependencies with a clear, evidence-backed implementation path.
- Long term (3–5 years): acceptable only when supported by evidence of emerging trends, not pure speculation.
- "fail": essential short/medium prerequisites are unmet with no credible path (too far / infeasible) → not passed.
- "pass": short-term key building blocks are ready and the medium-term path is clear → passed.

If search evidence is insufficient to falsify the idea on a dimension, verdict is "pass" for that dimension."""
        data = self._llm.chat_json(
            self._model_id,
            REVIEWER_SYSTEM,
            prompt,
            stream_meta={
                "model": self.slot,
                "phase": "review",
                "label": f"Reviewing idea ({self.slot})",
            },
        )
        report = ReviewerRoundReport(
            reviewer=self.slot,
            novelty=NoveltyAssessment.model_validate(_assessment_payload(data.get("novelty"))),
            feasibility=FeasibilityAssessment.model_validate(
                _assessment_payload(data.get("feasibility"))
            ),
            importance=ImportanceAssessment.model_validate(
                _assessment_payload(data.get("importance"))
            ),
        )
        return self._dedupe_report_evidence(report)

    @staticmethod
    def _dedupe_report_evidence(report: ReviewerRoundReport) -> ReviewerRoundReport:
        novelty = report.novelty.model_copy(
            update={"evidence_paper_ids": dedupe_paper_ids(report.novelty.evidence_paper_ids)}
        )
        feasibility = report.feasibility.model_copy(
            update={"evidence_paper_ids": dedupe_paper_ids(report.feasibility.evidence_paper_ids)}
        )
        importance = report.importance.model_copy(
            update={"evidence_paper_ids": dedupe_paper_ids(report.importance.evidence_paper_ids)}
        )
        return report.model_copy(
            update={
                "novelty": novelty,
                "feasibility": feasibility,
                "importance": importance,
            }
        )

    def gate_ballot(self, idea: ResearchIdea, debate_summary: str) -> GateBallot:
        prompt = f"""Final gate vote for research idea:
{idea.model_dump_json(indent=2)}

Debate summary:
{debate_summary}

Vote whether the idea passes each gate based on evidence sufficiency.
Return JSON:
{{
  "novelty_vote": "pass" | "fail",
  "feasibility_vote": "pass" | "fail",
  "rationale": "..."
}}"""
        data = self._llm.chat_json(
            self._model_id,
            REVIEWER_SYSTEM,
            prompt,
            stream_meta={
                "model": self.slot,
                "phase": "gate_ballot",
                "label": f"Gate vote ({self.slot})",
            },
        )
        return GateBallot(
            reviewer=self.slot,
            novelty_vote=GateVote(data["novelty_vote"]),
            feasibility_vote=GateVote(data["feasibility_vote"]),
            rationale=data["rationale"],
        )


def aggregate_importance(reports: list[ReviewerRoundReport]) -> ImportanceLevel:
    weights = {ImportanceLevel.HIGH: 3, ImportanceLevel.MEDIUM: 2, ImportanceLevel.LOW: 1}
    if not reports:
        return ImportanceLevel.LOW
    score = sum(weights[report.importance.level] for report in reports) / len(reports)
    if score >= 2.4:
        return ImportanceLevel.HIGH
    if score >= 1.7:
        return ImportanceLevel.MEDIUM
    return ImportanceLevel.LOW


def any_evaluation_failed(reports: list[ReviewerRoundReport]) -> bool:
    for report in reports:
        if report.novelty.verdict == EvaluationVerdict.FAIL:
            return True
        if report.feasibility.verdict == EvaluationVerdict.FAIL:
            return True
    return False


# Backward-compatible alias.
any_challenge_upheld = any_evaluation_failed


def passes_gate_votes(ballots: list[GateBallot], *, threshold: int | None = None) -> tuple[bool, bool]:
    if threshold is None:
        from ai_professor.models.participants import gate_vote_threshold

        threshold = gate_vote_threshold(len(ballots))
    novelty_pass = sum(1 for ballot in ballots if ballot.novelty_vote == GateVote.PASS)
    feasibility_pass = sum(1 for ballot in ballots if ballot.feasibility_vote == GateVote.PASS)
    return novelty_pass >= threshold, feasibility_pass >= threshold
