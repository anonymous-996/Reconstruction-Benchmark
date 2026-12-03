"""Rerank retrieved papers by semantic similarity."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ai_professor.evaluation.hindsight import paper_encoding
from ai_professor.models.enums import HindSightSimilarityBackend
from ai_professor.models.schemas import PaperRecord

if TYPE_CHECKING:
    from ai_professor.evaluation.embedding import Specter2Encoder


def rerank_papers_by_similarity(
    query_text: str,
    papers: list[PaperRecord],
    *,
    backend: HindSightSimilarityBackend,
    encoder: Specter2Encoder | None = None,
) -> list[PaperRecord]:
    if not papers or backend == HindSightSimilarityBackend.KEYWORD:
        return papers

    if encoder is None:
        raise ValueError("encoder is required for SPECTER2 evidence reranking")

    normalized_query = query_text.strip()
    if not normalized_query:
        return papers

    texts = [normalized_query, *[paper_encoding(paper) for paper in papers]]
    vectors = encoder.encode_texts(texts)
    if len(vectors) != len(texts):
        raise RuntimeError("Embedding encoder returned unexpected vector count")

    query_vector = vectors[0]
    scored: list[tuple[float, PaperRecord]] = []
    for paper, paper_vector in zip(papers, vectors[1:], strict=True):
        score = encoder.cosine_similarity(query_vector, paper_vector)
        scored.append((score, paper))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        paper.model_copy(update={"relevance_score": round(score, 4)})
        for score, paper in scored
    ]
