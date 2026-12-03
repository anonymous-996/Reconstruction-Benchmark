"""LLM judge for reconstruction benchmark evaluation."""

from __future__ import annotations

import json

import logging

from ai_professor.agents.prompts import RECONSTRUCTION_JUDGE_SYSTEM
from ai_professor.llm.openrouter import OpenRouterClient, OpenRouterError
from ai_professor.models.schemas import (
    PlausibleIdea,
    ReconstructionHypothesisVerdict,
    ReconstructionJudgeVerdict,
    ReconstructionResult,
    ResearchIdea,
)

logger = logging.getLogger(__name__)


class JudgeModelSkipped(RuntimeError):
    """Raised when a judge model should be omitted (e.g. content_filter)."""


def _title_abstract_block(*, title: str, abstract: str, label: str) -> str:
    return f"""{label}:
Title: {title.strip()}
Abstract: {abstract.strip() or "(No abstract available.)"}"""


def _hypothesis_block(hypothesis: PlausibleIdea) -> str:
    return _title_abstract_block(
        title=hypothesis.title,
        abstract=hypothesis.summary,
        label="Hypothesis",
    )


def _parse_matched(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    if text in {"true", "match", "matched", "yes", "hit"}:
        return True
    if text in {"false", "no_match", "no-match", "miss", "unmatched", "no"}:
        return False
    return False


class ReconstructionJudge:
    def __init__(self, llm: OpenRouterClient, model_id: str, *, slot: str = "judge") -> None:
        self._llm = llm
        self._model_id = model_id
        self._slot = slot

    def judge(
        self,
        seed_title: str,
        seed_abstract: str,
        reconstruction: ReconstructionResult,
        *,
        hypothesis_origin_model_ids: list[str] | None = None,
        recuse_origin_without_api: bool = False,
    ) -> ReconstructionJudgeVerdict:
        """Judge each hypothesis against the seed paper.

        When ``recuse_origin_without_api`` is true, hypotheses whose
        ``origin_proposer_model_id`` matches this judge are recorded as
        unmatched without an LLM call (multi-agent COI / origin recusal).
        """
        from ai_professor.models.participants import normalize_model_id

        origin_ids = list(hypothesis_origin_model_ids or [])
        if not origin_ids:
            origin_ids = [
                hyp.origin_proposer_model_id or ""
                for hyp in reconstruction.hypotheses
            ]
        judge_norm = normalize_model_id(self._model_id)

        hypothesis_verdicts: list[ReconstructionHypothesisVerdict] = []
        for index, hypothesis in enumerate(reconstruction.hypotheses, start=1):
            hypothesis_id = f"hypothesis-{index}"
            origin = ""
            if index - 1 < len(origin_ids):
                origin = normalize_model_id(origin_ids[index - 1])
            if (
                recuse_origin_without_api
                and origin
                and origin == judge_norm
            ):
                hypothesis_verdicts.append(
                    ReconstructionHypothesisVerdict(
                        hypothesis_id=hypothesis_id,
                        matched=False,
                        rationale="[recused: judge authored this hypothesis]",
                    )
                )
                continue
            matched, rationale = self._judge_hypothesis(
                seed_title,
                seed_abstract,
                hypothesis,
                hypothesis_id=hypothesis_id,
            )
            hypothesis_verdicts.append(
                ReconstructionHypothesisVerdict(
                    hypothesis_id=hypothesis_id,
                    matched=matched,
                    rationale=rationale,
                )
            )

        matched_ids = [
            item.hypothesis_id for item in hypothesis_verdicts if item.matched
        ]
        return ReconstructionJudgeVerdict(
            judge_slot=self._slot,
            judge_model_id=self._model_id,
            verdict="match" if matched_ids else "no_match",
            matched_hypothesis_id=matched_ids[0] if matched_ids else None,
            hypothesis_verdicts=hypothesis_verdicts,
        )

    def _judge_hypothesis(
        self,
        seed_title: str,
        seed_abstract: str,
        hypothesis: PlausibleIdea,
        *,
        hypothesis_id: str,
    ) -> tuple[bool, str]:
        prompt = f"""{_title_abstract_block(title=seed_title, abstract=seed_abstract, label="Seed paper")}

{_hypothesis_block(hypothesis)}

Return JSON:
{{
  "matched": true | false,
  "rationale": "One or two concise sentences explaining the decision."
}}

Decide whether this single hypothesis describes the same core research idea as the seed paper, using only the supplied titles and abstracts."""
        try:
            data = self._llm.chat_json(
                self._model_id,
                RECONSTRUCTION_JUDGE_SYSTEM,
                prompt,
                stream_meta={
                    "model": self._slot,
                    "phase": "reconstruction_judge",
                    "label": f"Judging {hypothesis_id} against seed paper",
                },
            )
        except OpenRouterError as exc:
            # content_filter / empty refusal: skip this judge model entirely
            # rather than counting a synthetic no-match vote.
            logger.warning(
                "Judge %s (%s) failed on %s; skipping judge model: %s",
                self._model_id,
                self._slot,
                hypothesis_id,
                exc,
            )
            raise JudgeModelSkipped(
                f"Judge {self._model_id} skipped on {hypothesis_id}: {exc}"
            ) from exc
        matched = data.get("matched")
        if matched is None:
            matched = data.get("verdict")
        rationale = str(data.get("rationale") or "").strip()
        return _parse_matched(matched), rationale


def hypothesis_index(hypothesis_id: str | None) -> int | None:
    if not hypothesis_id:
        return None
    text = hypothesis_id.strip().lower()
    if text.startswith("hypothesis-"):
        try:
            return int(text.split("-", 1)[1])
        except ValueError:
            return None
    return None


def _matched_hypothesis_ids(verdict: ReconstructionJudgeVerdict) -> set[str]:
    if verdict.hypothesis_verdicts:
        return {
            item.hypothesis_id
            for item in verdict.hypothesis_verdicts
            if item.matched
        }
    if verdict.verdict in {"hit", "match"} and verdict.matched_hypothesis_id:
        return {verdict.matched_hypothesis_id}
    return set()


def match_count(reconstruction: ReconstructionResult, verdict: ReconstructionJudgeVerdict) -> int:
    matched_ids = _matched_hypothesis_ids(verdict)
    return sum(
        1
        for index in range(1, len(reconstruction.hypotheses) + 1)
        if f"hypothesis-{index}" in matched_ids
    )


def compute_case_match_rate(
    reconstruction: ReconstructionResult,
    verdict: ReconstructionJudgeVerdict,
) -> tuple[float, int]:
    n = len(reconstruction.hypotheses)
    if n == 0:
        return 0.0, 0
    c = match_count(reconstruction, verdict)
    return round(c / n, 4), c


def format_ground_truth_for_audit(ground_truth: ResearchIdea) -> dict[str, str]:
    return json.loads(ground_truth.model_dump_json())
