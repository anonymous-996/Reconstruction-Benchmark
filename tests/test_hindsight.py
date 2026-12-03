"""Tests for HindSight scoring."""

import numpy as np

from ai_professor.evaluation.hindsight import (
    evaluate_idea_against_future_papers,
    format_hindsight_assessment,
    idea_encoding,
    keyword_semantic_similarity,
    paper_encoding,
    paper_impact_score,
    specter2_similarity_scores,
)
from ai_professor.evaluation.research_domain import ResearchDomain, is_top_venue
from ai_professor.models.enums import HindSightSimilarityBackend
from ai_professor.models.schemas import HindsightAssessment, HindsightMatch, PaperRecord, ResearchIdea


def _idea() -> ResearchIdea:
    return ResearchIdea(
        title="Balanced Gradient Alignment for Preference Optimization",
        summary="Align preferred and dispreferred gradient updates in DPO training.",
        problem_gap="DPO updates are asymmetric.",
        proposed_approach="Add a squared-difference penalty on gradient fields.",
        expected_contribution="More stable preference optimization.",
    )


def _future_paper(
    *,
    paper_id: str,
    title: str,
    abstract: str,
    published: str,
    citations: int,
    venue: str | None = None,
) -> PaperRecord:
    return PaperRecord(
        paper_id=paper_id,
        title=title,
        abstract=abstract,
        published=published,
        source="semantic_scholar",
        citation_count=citations,
        venue=venue,
    )


class _MockEncoder:
    def __init__(self, vectors_by_text: dict[str, np.ndarray]) -> None:
        self._vectors_by_text = vectors_by_text

    def encode_texts(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vectors_by_text[text] for text in texts]

    @staticmethod
    def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
        return float(np.dot(left, right))


def test_idea_and_paper_encoding_follow_hindsight_format() -> None:
    idea = _idea()
    paper = _future_paper(
        paper_id="p1",
        title="Balanced Gradient Alignment DPO",
        abstract="symmetric gradient updates in preference optimization",
        published="2024",
        citations=1,
    )
    assert idea_encoding(idea) == (
        "DPO updates are asymmetric. [SEP] Add a squared-difference penalty on gradient fields."
    )
    assert paper_encoding(paper) == (
        "Balanced Gradient Alignment DPO [SEP] "
        "symmetric gradient updates in preference optimization"
    )


def test_is_top_venue() -> None:
    assert is_top_venue("International Conference on Learning Representations", ResearchDomain.AI) is True
    assert is_top_venue("Workshop on Random Topics", ResearchDomain.AI) is False
    assert is_top_venue("Physical Review Letters", ResearchDomain.PHYSICS) is True
    assert is_top_venue("NeurIPS 2024", ResearchDomain.PHYSICS) is False


def test_keyword_semantic_similarity_prefers_related_title() -> None:
    idea = _idea()
    related = _future_paper(
        paper_id="p1",
        title="Balanced Gradient Alignment DPO",
        abstract="We study symmetric gradient alignment for direct preference optimization.",
        published="2024",
        citations=10,
    )
    unrelated = _future_paper(
        paper_id="p2",
        title="Vision Transformers for Medical Imaging",
        abstract="Segmentation with transformers.",
        published="2024",
        citations=100,
    )
    assert keyword_semantic_similarity(idea, related) > keyword_semantic_similarity(idea, unrelated)


def test_specter2_similarity_scores_use_batch_embeddings() -> None:
    idea = _idea()
    related = _future_paper(
        paper_id="p1",
        title="Balanced Gradient Alignment DPO",
        abstract="gradient alignment for DPO",
        published="2024",
        citations=10,
    )
    unrelated = _future_paper(
        paper_id="p2",
        title="Vision Transformers for Medical Imaging",
        abstract="segmentation",
        published="2024",
        citations=100,
    )
    encoder = _MockEncoder(
        {
            idea_encoding(idea): np.array([1.0, 0.0], dtype=np.float32),
            paper_encoding(related): np.array([0.99, 0.01], dtype=np.float32),
            paper_encoding(unrelated): np.array([0.0, 1.0], dtype=np.float32),
        }
    )
    scores = specter2_similarity_scores(idea, [related, unrelated], encoder)
    assert scores[0][0] > scores[1][0]


def test_evaluate_idea_scores_high_impact_match() -> None:
    idea = _idea()
    papers = [
        _future_paper(
            paper_id="low",
            title="Balanced Gradient Alignment DPO",
            abstract="gradient alignment for DPO",
            published="2024",
            citations=5,
            venue="Random Workshop",
        ),
        _future_paper(
            paper_id="high",
            title="Balanced Gradient Alignment for DPO",
            abstract="symmetric gradient updates in preference optimization",
            published="2024",
            citations=120,
            venue="NeurIPS 2024",
        ),
    ]
    assessment = evaluate_idea_against_future_papers(
        idea,
        papers,
        similarity_threshold=0.1,
        similarity_backend=HindSightSimilarityBackend.KEYWORD,
    )
    assert assessment.score > 0
    assert assessment.match_count >= 1
    assert assessment.top_matches[0].paper_id == "high"
    assert assessment.detected_domain == ResearchDomain.AI.value
    assert assessment.top_matches[0].abstract is not None


def test_evaluate_idea_returns_zero_without_matches() -> None:
    idea = _idea()
    papers = [
        _future_paper(
            paper_id="far",
            title="Protein Folding with CNNs",
            abstract="unrelated biology work",
            published="2024",
            citations=500,
            venue="Nature",
        )
    ]
    assessment = evaluate_idea_against_future_papers(
        idea,
        papers,
        similarity_threshold=0.9,
        similarity_backend=HindSightSimilarityBackend.KEYWORD,
    )
    assert assessment.score == 0.0
    assert assessment.match_count == 0


def test_evaluate_idea_with_specter2_backend() -> None:
    idea = _idea()
    paper = _future_paper(
        paper_id="high",
        title="Balanced Gradient Alignment for DPO",
        abstract="symmetric gradient updates in preference optimization",
        published="2024",
        citations=120,
        venue="NeurIPS 2024",
    )
    encoder = _MockEncoder(
        {
            idea_encoding(idea): np.array([1.0, 0.0], dtype=np.float32),
            paper_encoding(paper): np.array([0.99, 0.01], dtype=np.float32),
        }
    )
    assessment = evaluate_idea_against_future_papers(
        idea,
        [paper],
        similarity_threshold=0.9,
        similarity_backend=HindSightSimilarityBackend.SPECTER2,
        encoder=encoder,
    )
    assert assessment.score > 0
    assert assessment.match_count == 1


def test_paper_impact_score_weights_citations_and_venue() -> None:
    paper = _future_paper(
        paper_id="p",
        title="x",
        abstract="y",
        published="2024",
        citations=100,
        venue="ICLR",
    )
    normalized = {"p": 1.0}
    assert paper_impact_score(paper, normalized_citations=normalized, domain=ResearchDomain.AI) == 1.0


def test_format_hindsight_assessment_includes_score_and_matches() -> None:
    assessment = HindsightAssessment(
        score=0.82,
        match_count=1,
        top_matches=[
            HindsightMatch(
                paper_id="p1",
                title="Follow-up Paper",
                abstract="Important follow-up work.",
                similarity=0.93,
                impact_score=0.82,
                citation_count=42,
                venue="NeurIPS",
            )
        ],
    )
    text = format_hindsight_assessment(assessment)
    assert "0.820" in text
    assert "Follow-up Paper" in text
    assert "NeurIPS" in text


def test_format_hindsight_assessment_warns_on_zero_matches() -> None:
    text = format_hindsight_assessment(HindsightAssessment(score=0.0, match_count=0))
    assert "future-impact score: 0.000" in text
    assert "no influential follow-up" in text.lower() or "real-world follow-through" in text.lower()
