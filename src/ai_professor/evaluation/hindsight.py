"""HindSight time-split evaluation against future publications."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

from ai_professor.evaluation.research_domain import (
    ResearchDomain,
    detect_domain_from_idea,
    is_top_venue,
)
from ai_professor.models.enums import HindSightSimilarityBackend
from ai_professor.models.schemas import HindsightAssessment, HindsightMatch, PaperRecord, ResearchIdea
from ai_professor.search.keywords import extract_keywords, keyword_overlap_score, title_similarity_score

if TYPE_CHECKING:
    from ai_professor.evaluation.embedding import Specter2Encoder

ENCODING_SEPARATOR = " [SEP] "


def idea_document(idea: ResearchIdea) -> str:
    return "\n".join(
        part
        for part in (
            idea.title,
            idea.summary,
            idea.problem_gap,
            idea.proposed_approach,
            idea.expected_contribution,
        )
        if part
    )


def idea_encoding(idea: ResearchIdea) -> str:
    """HindSight paper format: problem ⊕ method."""
    parts = [idea.problem_gap.strip(), idea.proposed_approach.strip()]
    parts = [part for part in parts if part]
    if parts:
        return ENCODING_SEPARATOR.join(parts)
    return idea_document(idea)


def paper_encoding(paper: PaperRecord) -> str:
    """HindSight paper format: title ⊕ abstract."""
    parts = [paper.title.strip(), paper.abstract.strip()]
    return ENCODING_SEPARATOR.join(part for part in parts if part)


def keyword_semantic_similarity(idea: ResearchIdea, paper: PaperRecord) -> float:
    keywords = extract_keywords(idea_document(idea))
    overlap = keyword_overlap_score(keywords, paper.title, paper.abstract)
    title_score = title_similarity_score(idea.title, paper.title)
    return max(overlap, title_score * 0.85)


def specter2_similarity_scores(
    idea: ResearchIdea,
    papers: list[PaperRecord],
    encoder: Specter2Encoder,
) -> list[tuple[float, PaperRecord]]:
    if not papers:
        return []
    texts = [idea_encoding(idea), *[paper_encoding(paper) for paper in papers]]
    vectors = encoder.encode_texts(texts)
    if len(vectors) != len(texts):
        raise RuntimeError("Embedding encoder returned unexpected vector count")
    idea_vector = vectors[0]
    return [
        (encoder.cosine_similarity(idea_vector, paper_vector), paper)
        for paper, paper_vector in zip(papers, vectors[1:], strict=True)
    ]


def semantic_similarity(
    idea: ResearchIdea,
    paper: PaperRecord,
    *,
    backend: HindSightSimilarityBackend = HindSightSimilarityBackend.KEYWORD,
    encoder: Specter2Encoder | None = None,
) -> float:
    if backend == HindSightSimilarityBackend.SPECTER2:
        if encoder is None:
            raise ValueError("encoder is required for SPECTER2 similarity backend")
        scores = specter2_similarity_scores(idea, [paper], encoder)
        return scores[0][0] if scores else 0.0
    return keyword_semantic_similarity(idea, paper)


def paper_impact_score(
    paper: PaperRecord,
    *,
    normalized_citations: dict[str, float],
    domain: ResearchDomain,
) -> float:
    citation_component = normalized_citations.get(paper.paper_id, 0.0)
    venue_component = 1.0 if is_top_venue(paper.venue, domain) else 0.0
    return 0.6 * citation_component + 0.4 * venue_component


def normalize_citations(
    papers: list[PaperRecord],
    *,
    citation_counts: dict[str, int],
) -> dict[str, float]:
    values = [float(citation_counts.get(paper.paper_id, paper.citation_count or 0)) for paper in papers]
    if not values:
        return {}
    minimum = min(values)
    maximum = max(values)
    if maximum == minimum:
        return {paper.paper_id: 1.0 if maximum > 0 else 0.0 for paper in papers}
    return {
        paper.paper_id: (float(citation_counts.get(paper.paper_id, paper.citation_count or 0)) - minimum)
        / (maximum - minimum)
        for paper in papers
    }


def evaluate_idea_against_future_papers(
    idea: ResearchIdea,
    future_papers: list[PaperRecord],
    *,
    similarity_threshold: float,
    top_k: int = 20,
    similarity_backend: HindSightSimilarityBackend = HindSightSimilarityBackend.SPECTER2,
    encoder: Specter2Encoder | None = None,
) -> HindsightAssessment:
    if not future_papers:
        return HindsightAssessment(score=0.0, match_count=0, top_matches=[])

    domain = detect_domain_from_idea(idea)

    if similarity_backend == HindSightSimilarityBackend.SPECTER2:
        if encoder is None:
            raise ValueError("encoder is required for SPECTER2 similarity backend")
        ranked = specter2_similarity_scores(idea, future_papers, encoder)
        ranked.sort(key=lambda item: item[0], reverse=True)
        ranked = ranked[:top_k]
    else:
        ranked = sorted(
            ((keyword_semantic_similarity(idea, paper), paper) for paper in future_papers),
            key=lambda item: item[0],
            reverse=True,
        )[:top_k]

    matches = [(score, paper) for score, paper in ranked if score >= similarity_threshold]
    if not matches:
        return HindsightAssessment(
            score=0.0,
            match_count=0,
            top_matches=[],
            detected_domain=domain.value,
        )

    matched_papers = [paper for _, paper in matches]
    normalized = normalize_citations(matched_papers, citation_counts={})
    top_matches: list[HindsightMatch] = []
    best_score = 0.0
    for similarity, paper in matches:
        impact = paper_impact_score(paper, normalized_citations=normalized, domain=domain)
        best_score = max(best_score, impact)
        top_matches.append(
            HindsightMatch(
                paper_id=paper.paper_id,
                title=paper.title,
                abstract=paper.abstract or None,
                url=paper.url,
                similarity=round(similarity, 4),
                impact_score=round(impact, 4),
                citation_count=paper.citation_count,
                venue=paper.venue,
                published=paper.published,
            )
        )
    top_matches.sort(key=lambda item: item.impact_score, reverse=True)
    return HindsightAssessment(
        score=round(best_score, 4),
        match_count=len(matches),
        top_matches=top_matches[:5],
        detected_domain=domain.value,
    )


def ground_truth_window_end(cutoff: date, *, days: int) -> date:
    from datetime import timedelta

    return cutoff + timedelta(days=days)


def format_hindsight_assessment(assessment: HindsightAssessment | None) -> str:
    """Render HindSight scores for LLM tournament prompts."""
    if assessment is None:
        return "HindSight score: unavailable."

    lines = [
        f"HindSight future-impact score: {assessment.score:.3f} "
        f"({assessment.match_count} post-cutoff match(es) above threshold)",
    ]
    if assessment.detected_domain:
        lines.append(f"Detected research domain: {assessment.detected_domain}")
    if not assessment.top_matches:
        lines.append(
            "No semantically similar high-impact publications appeared after the cutoff — "
            "this idea may sound novel but lacked real-world follow-through."
        )
        return "\n".join(lines)

    lines.append("Top matching post-cutoff publications:")
    for index, match in enumerate(assessment.top_matches, start=1):
        venue = f" · {match.venue}" if match.venue else ""
        published = f" · {match.published}" if match.published else ""
        citations = (
            f" · {match.citation_count} citations"
            if match.citation_count is not None
            else ""
        )
        lines.append(
            f"{index}. {match.title} "
            f"(similarity={match.similarity:.3f}, impact={match.impact_score:.3f}"
            f"{venue}{published}{citations})"
        )
        if match.abstract:
            lines.append(f"   Abstract: {match.abstract[:400]}")
    return "\n".join(lines)
