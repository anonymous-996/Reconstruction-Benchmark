"""Tests for blind reconstruction scoring."""

import numpy as np

from ai_professor.evaluation.reconstruction import (
    score_reconstruction_against_target,
    select_proxy_hypothesis,
)
from ai_professor.models.enums import HindSightSimilarityBackend
from ai_professor.models.schemas import PaperRecord, PlausibleIdea, ReconstructionResult


def _idea(
    title: str,
    *,
    plausibility: str = "medium",
    support_refs: list[str] | None = None,
    summary: str | None = None,
) -> PlausibleIdea:
    return PlausibleIdea(
        title=title,
        summary=summary or title,
        problem_gap="gap",
        proposed_approach="approach",
        expected_contribution="contrib",
        plausibility=plausibility,
        support_refs=support_refs or [],
    )


def test_plausible_idea_flattens_nested_support_refs() -> None:
    idea = PlausibleIdea.model_validate(
        {
            "title": "Test",
            "summary": "summary",
            "problem_gap": "gap",
            "proposed_approach": "approach",
            "expected_contribution": "contrib",
            "support_refs": [["ref-042", "ref-015", "ref-017"]],
        }
    )
    assert idea.support_refs == ["ref-042", "ref-015", "ref-017"]


def test_select_proxy_prefers_high_plausibility() -> None:
    reconstruction = ReconstructionResult(
        hypotheses=[
            _idea("Low", plausibility="low", support_refs=["ref-001"]),
            _idea("High", plausibility="high", support_refs=["ref-001", "ref-002"]),
            _idea("Medium", plausibility="medium", support_refs=["ref-003"]),
        ]
    )
    proxy = select_proxy_hypothesis(reconstruction)
    assert proxy.title == "High"


def test_blind_reconstruction_score_uses_target_paper() -> None:
    target = PaperRecord(
        paper_id="target-1",
        title="Balanced Gradient Alignment for Preference Optimization",
        abstract="We study symmetric gradient alignment for direct preference optimization.",
        source="test",
    )
    reconstruction = ReconstructionResult(
        hypotheses=[
            _idea(
                "Unrelated widgets",
                summary="Widgets for chemistry",
            ),
            _idea(
                "Balanced Gradient Alignment for Preference Optimization",
                summary="Symmetric gradient alignment for preference optimization.",
                plausibility="high",
            ),
        ]
    )
    score = score_reconstruction_against_target(reconstruction, target)
    assert score.best_score > 0.2
    assert score.best_hypothesis_id == "hypothesis-2"
    assert score.cosine_similarity_backend == HindSightSimilarityBackend.KEYWORD.value
    assert score.best_cosine_score >= 0.0


class _MockEncoder:
    def encode_texts(self, texts: list[str]) -> list[np.ndarray]:
        vectors = [np.array([1.0, 0.0], dtype=np.float32)]
        for index, _text in enumerate(texts[1:], start=1):
            if index == 2:
                vectors.append(np.array([1.0, 0.0], dtype=np.float32))
            else:
                vectors.append(np.array([0.0, 1.0], dtype=np.float32))
        return vectors

    @staticmethod
    def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
        left_norm = left / np.linalg.norm(left)
        right_norm = right / np.linalg.norm(right)
        return float(np.dot(left_norm, right_norm))


def test_reconstruction_cosine_similarity_uses_specter2_encoder() -> None:
    target = PaperRecord(
        paper_id="target-1",
        title="Balanced Gradient Alignment for Preference Optimization",
        abstract="We study symmetric gradient alignment for direct preference optimization.",
        source="test",
    )
    reconstruction = ReconstructionResult(
        hypotheses=[
            _idea("Unrelated widgets", summary="Widgets for chemistry"),
            _idea(
                "Balanced Gradient Alignment for Preference Optimization",
                summary="Symmetric gradient alignment for preference optimization.",
                plausibility="high",
            ),
        ]
    )
    score = score_reconstruction_against_target(
        reconstruction,
        target,
        similarity_backend=HindSightSimilarityBackend.SPECTER2,
        encoder=_MockEncoder(),
    )
    assert score.cosine_similarity_backend == HindSightSimilarityBackend.SPECTER2.value
    assert score.best_cosine_hypothesis_id == "hypothesis-2"
    assert score.best_cosine_score > score.cosine_hypothesis_scores[0]["cosine_similarity"]
