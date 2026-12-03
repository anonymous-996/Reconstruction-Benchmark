"""Tests for research-domain detection and venue rules."""

from ai_professor.evaluation.research_domain import (
    ResearchDomain,
    detect_domain_from_idea,
    detect_research_domain,
    is_top_venue,
)
from ai_professor.models.schemas import ResearchIdea


def test_detect_ai_domain_from_idea() -> None:
    idea = ResearchIdea(
        title="Balanced Gradient Alignment for Preference Optimization",
        summary="Align preferred and dispreferred gradient updates in DPO training.",
        problem_gap="DPO updates are asymmetric.",
        proposed_approach="Add a squared-difference penalty on gradient fields.",
        expected_contribution="More stable preference optimization.",
    )
    assert detect_domain_from_idea(idea) == ResearchDomain.AI


def test_detect_physics_domain() -> None:
    text = "We study quantum photon dynamics in condensed matter superconductors."
    assert detect_research_domain(text) == ResearchDomain.PHYSICS


def test_detect_chemistry_domain() -> None:
    text = "We report a new catalysis pathway for organic synthesis on oxide catalysts."
    assert detect_research_domain(text) == ResearchDomain.CHEMISTRY


def test_top_venues_are_domain_specific() -> None:
    assert is_top_venue("NeurIPS 2024", ResearchDomain.AI) is True
    assert is_top_venue("NeurIPS 2024", ResearchDomain.PHYSICS) is False
    assert is_top_venue("Physical Review Letters", ResearchDomain.PHYSICS) is True
    assert is_top_venue("Journal of the American Chemical Society", ResearchDomain.CHEMISTRY) is True
    assert is_top_venue("Nature Chemistry", ResearchDomain.CHEMISTRY) is True
    assert is_top_venue("Nature Physics", ResearchDomain.PHYSICS) is True
    assert is_top_venue("Science Advances", ResearchDomain.PHYSICS) is True
    assert is_top_venue("Science Advances", ResearchDomain.CHEMISTRY) is True
    assert is_top_venue("ICLR", ResearchDomain.UNKNOWN) is False


def test_computer_science_is_not_science_journal() -> None:
    assert is_top_venue("Computer Science Review", ResearchDomain.PHYSICS) is False
