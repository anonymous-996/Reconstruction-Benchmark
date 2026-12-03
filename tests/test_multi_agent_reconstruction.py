"""Tests for Multi-agent reconstruction helpers and Judge COI."""

from unittest.mock import MagicMock

import pytest

from ai_professor.models.enums import ReconstructionMode
from ai_professor.models.schemas import (
    PlausibleIdea,
    ReconstructionHypothesisVerdict,
    ReconstructionJudgeVerdict,
    ReconstructionResult,
)
from ai_professor.pipeline.multi_agent_reconstruction import (
    MULTI_AGENT_PROPOSER_MODEL_ID,
    MULTI_AGENT_PROPOSER_SLOT,
    _as_plausible,
    _fallback_winner,
)
from ai_professor.pipeline.reference_pipeline import apply_hypothesis_origin_recusal
from ai_professor.models.enums import ImportanceLevel
from ai_professor.models.schemas import IdeaSessionResult, ResearchIdea


def _idea(title: str, *, origin_model: str | None = None) -> PlausibleIdea:
    return PlausibleIdea(
        title=title,
        summary=title,
        problem_gap="gap",
        proposed_approach="approach",
        expected_contribution="contrib",
        plausibility="high",
        origin_proposer_model_id=origin_model,
    )


def test_as_plausible_preserves_origin_and_support_refs() -> None:
    origin = _idea("orig", origin_model="openai/gpt")
    origin.support_refs = ["ref-001"]
    revised = ResearchIdea(
        title="rev",
        summary="rev",
        problem_gap="g",
        proposed_approach="a",
        expected_contribution="c",
        revision=1,
    )
    out = _as_plausible(
        revised,
        origin=origin,
        proposer_slot="gpt",
        proposer_model_id="openai/gpt",
    )
    assert out.title == "rev"
    assert out.support_refs == ["ref-001"]
    assert out.origin_proposer == "gpt"
    assert out.origin_proposer_model_id == "openai/gpt"


def test_apply_hypothesis_origin_recusal_blocks_self_match() -> None:
    verdict = ReconstructionJudgeVerdict(
        judge_slot="judge",
        judge_model_id="openai/gpt",
        verdict="match",
        matched_hypothesis_id="hypothesis-1",
        hypothesis_verdicts=[
            ReconstructionHypothesisVerdict(
                hypothesis_id="hypothesis-1",
                matched=True,
                rationale="looks good",
            ),
            ReconstructionHypothesisVerdict(
                hypothesis_id="hypothesis-2",
                matched=True,
            ),
        ],
    )
    updated = apply_hypothesis_origin_recusal(
        verdict,
        hypothesis_origin_model_ids=["openai/gpt", "anthropic/claude"],
        judge_model_id="openai/gpt",
    )
    assert updated.hypothesis_verdicts[0].matched is False
    assert "recused" in updated.hypothesis_verdicts[0].rationale
    assert updated.hypothesis_verdicts[1].matched is True
    assert updated.matched_hypothesis_id == "hypothesis-2"
    assert updated.verdict == "match"


def test_fallback_winner_prefers_higher_fit() -> None:
    def _session(proposer: str, *, importance: ImportanceLevel) -> IdeaSessionResult:
        idea = ResearchIdea(
            title=proposer,
            summary=proposer,
            problem_gap="g",
            proposed_approach="a",
            expected_contribution="c",
        )
        return IdeaSessionResult(
            proposer=proposer,
            reviewers=[],
            seed_paper_id="x",
            initial_idea=idea,
            final_idea=idea,
            rounds=[],
            gate_ballots=[],
            passed_gate=True,
            aggregate_importance=importance,
        )

    sessions = [
        _session("a", importance=ImportanceLevel.LOW),
        _session("b", importance=ImportanceLevel.HIGH),
    ]
    winner = _fallback_winner(sessions)
    assert winner.proposer == "b"


def test_multi_agent_constants() -> None:
    assert MULTI_AGENT_PROPOSER_SLOT == "multi-agent"
    assert MULTI_AGENT_PROPOSER_MODEL_ID == "multi-agent"
    assert ReconstructionMode.MULTI_AGENT.value == "multi_agent"


def test_judge_recuses_origin_without_api_call() -> None:
    """Origin-authored hypotheses are unmatched without calling the LLM."""
    from ai_professor.agents.reconstruction_judge import ReconstructionJudge

    llm = MagicMock()
    llm.chat_json.return_value = {
        "matched": True,
        "rationale": "same core idea",
    }
    reconstruction = ReconstructionResult(
        hypotheses=[
            _idea("from-gpt", origin_model="openai/gpt"),
            _idea("from-claude", origin_model="anthropic/claude"),
        ],
        selected_proxy=_idea("from-claude", origin_model="anthropic/claude"),
    )
    judge = ReconstructionJudge(llm, "openai/gpt", slot="judge")
    verdict = judge.judge(
        "Seed",
        "Abstract",
        reconstruction,
        hypothesis_origin_model_ids=["openai/gpt", "anthropic/claude"],
        recuse_origin_without_api=True,
    )
    assert llm.chat_json.call_count == 1
    assert verdict.hypothesis_verdicts[0].matched is False
    assert "recused" in verdict.hypothesis_verdicts[0].rationale
    assert verdict.hypothesis_verdicts[1].matched is True
    assert verdict.matched_hypothesis_id == "hypothesis-2"
