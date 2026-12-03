"""Tests for reconstruction judge prompt and verdict parsing."""

from unittest.mock import MagicMock

from ai_professor.agents.reconstruction_judge import ReconstructionJudge
from ai_professor.models.schemas import PlausibleIdea, ReconstructionResult


def _idea(title: str, summary: str) -> PlausibleIdea:
    return PlausibleIdea(
        title=title,
        summary=summary,
        problem_gap="gap",
        proposed_approach="approach",
        expected_contribution="contrib",
        plausibility="high",
    )


def test_judge_evaluates_each_hypothesis_separately() -> None:
    llm = MagicMock()
    llm.chat_json.side_effect = [
        {"matched": True, "rationale": "Same core monitoring problem and method."},
        {"matched": False, "rationale": "Focuses on a different research question."},
    ]
    judge = ReconstructionJudge(llm, "judge-model")
    reconstruction = ReconstructionResult(
        hypotheses=[
            _idea("Hypothesis one", "Summary one"),
            _idea("Hypothesis two", "Summary two"),
        ],
        selected_proxy=_idea("Hypothesis one", "Summary one"),
    )

    verdict = judge.judge(
        "Seed title",
        "Seed abstract text",
        reconstruction,
    )

    assert llm.chat_json.call_count == 2
    first_prompt = llm.chat_json.call_args_list[0].args[2]
    second_prompt = llm.chat_json.call_args_list[1].args[2]
    assert "Hypothesis one" in first_prompt
    assert "Hypothesis two" not in first_prompt
    assert "Hypothesis two" in second_prompt
    assert "Hypothesis one" not in second_prompt
    assert "problem_gap" not in first_prompt.lower()
    assert verdict.verdict == "match"
    assert verdict.matched_hypothesis_id == "hypothesis-1"
    assert [item.model_dump() for item in verdict.hypothesis_verdicts] == [
        {
            "hypothesis_id": "hypothesis-1",
            "matched": True,
            "rationale": "Same core monitoring problem and method.",
        },
        {
            "hypothesis_id": "hypothesis-2",
            "matched": False,
            "rationale": "Focuses on a different research question.",
        },
    ]
