"""Tests for ResearchIdea schema normalization."""

from ai_professor.models.schemas import ResearchIdea


def _base_idea_payload() -> dict[str, object]:
    return {
        "title": "Test idea",
        "summary": "Summary",
        "problem_gap": "Gap",
        "proposed_approach": "Approach",
        "expected_contribution": "Contribution",
    }


def test_key_dependencies_accepts_strings() -> None:
    idea = ResearchIdea.model_validate(
        {
            **_base_idea_payload(),
            "key_dependencies": ["Direct Preference Optimization", "Hugging Face TRL"],
        }
    )
    assert idea.key_dependencies == [
        "Direct Preference Optimization",
        "Hugging Face TRL",
    ]


def test_key_dependencies_normalizes_horizon_dicts() -> None:
    idea = ResearchIdea.model_validate(
        {
            **_base_idea_payload(),
            "key_dependencies": [
                {"name": "Direct Preference Optimization", "horizon": "short-term"},
                {"name": "Dynamic Loss Reweighting", "horizon": "medium-term"},
            ],
        }
    )
    assert idea.key_dependencies == [
        "Direct Preference Optimization (short-term)",
        "Dynamic Loss Reweighting (medium-term)",
    ]


def test_key_dependencies_normalizes_name_only_dicts() -> None:
    idea = ResearchIdea.model_validate(
        {
            **_base_idea_payload(),
            "key_dependencies": [{"name": "Pre-trained SFT checkpoint"}],
        }
    )
    assert idea.key_dependencies == ["Pre-trained SFT checkpoint"]


def test_research_idea_fills_missing_problem_gap_from_summary() -> None:
    idea = ResearchIdea.model_validate(
        {
            "title": "An End-to-End System",
            "summary": "Automates a pipeline that currently requires prohibitive manual effort.",
            "proposed_approach": "Train a unified model.",
            "expected_contribution": "Lower manual cost.",
        }
    )
    assert idea.problem_gap == idea.summary


def test_research_idea_accepts_common_llm_field_aliases() -> None:
    idea = ResearchIdea.model_validate(
        {
            "title": "Test idea",
            "summary": "Summary",
            "problem": "Gap from alias",
            "approach": "Approach from alias",
            "contribution": "Contribution from alias",
        }
    )
    assert idea.problem_gap == "Gap from alias"
    assert idea.proposed_approach == "Approach from alias"
    assert idea.expected_contribution == "Contribution from alias"
