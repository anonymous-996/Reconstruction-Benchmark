"""Blind reconstruction scoring against held-out target paper."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ai_professor.evaluation.hindsight import (
    idea_encoding,
    keyword_semantic_similarity,
    paper_encoding,
    semantic_similarity,
)
from ai_professor.models.enums import HindSightSimilarityBackend
from ai_professor.models.schemas import (
    BlindReconstructionScore,
    PaperRecord,
    PlausibleIdea,
    ReconstructionResult,
)

if TYPE_CHECKING:
    from ai_professor.evaluation.embedding import Specter2Encoder


def score_reconstruction_against_target(
    reconstruction: ReconstructionResult,
    target_paper: PaperRecord,
    *,
    similarity_backend: HindSightSimilarityBackend = HindSightSimilarityBackend.SPECTER2,
    encoder: Specter2Encoder | None = None,
) -> BlindReconstructionScore:
    if not reconstruction.hypotheses:
        return BlindReconstructionScore()

    keyword_scores: list[dict[str, float | str]] = []
    keyword_best = 0.0
    keyword_best_id: str | None = None

    for index, hypothesis in enumerate(reconstruction.hypotheses, start=1):
        hypothesis_id = f"hypothesis-{index}"
        similarity = keyword_semantic_similarity(hypothesis, target_paper)
        keyword_scores.append(
            {
                "hypothesis_id": hypothesis_id,
                "title": hypothesis.title,
                "score": round(similarity, 4),
                "plausibility": hypothesis.plausibility,
            }
        )
        if similarity > keyword_best:
            keyword_best = similarity
            keyword_best_id = hypothesis_id

    cosine_scores, cosine_best, cosine_best_id, backend_used = _cosine_scores_for_hypotheses(
        reconstruction.hypotheses,
        target_paper,
        backend=similarity_backend,
        encoder=encoder,
    )

    return BlindReconstructionScore(
        hypothesis_scores=keyword_scores,
        best_hypothesis_id=keyword_best_id,
        best_score=round(keyword_best, 4),
        cosine_hypothesis_scores=cosine_scores,
        best_cosine_hypothesis_id=cosine_best_id,
        best_cosine_score=round(cosine_best, 4),
        cosine_similarity_backend=backend_used,
    )


def _cosine_scores_for_hypotheses(
    hypotheses: list[PlausibleIdea],
    target_paper: PaperRecord,
    *,
    backend: HindSightSimilarityBackend,
    encoder: Specter2Encoder | None = None,
) -> tuple[list[dict[str, float | str]], float, str | None, str]:
    if not hypotheses:
        return [], 0.0, None, backend.value

    scores: list[dict[str, float | str]] = []
    best_score = 0.0
    best_id: str | None = None

    if backend == HindSightSimilarityBackend.SPECTER2 and encoder is not None:
        texts = [paper_encoding(target_paper), *[idea_encoding(item) for item in hypotheses]]
        vectors = encoder.encode_texts(texts)
        if len(vectors) != len(texts):
            raise RuntimeError("Embedding encoder returned unexpected vector count")
        paper_vector = vectors[0]
        for index, (hypothesis, idea_vector) in enumerate(
            zip(hypotheses, vectors[1:], strict=True),
            start=1,
        ):
            hypothesis_id = f"hypothesis-{index}"
            similarity = encoder.cosine_similarity(idea_vector, paper_vector)
            scores.append(
                {
                    "hypothesis_id": hypothesis_id,
                    "title": hypothesis.title,
                    "cosine_similarity": round(similarity, 4),
                    "plausibility": hypothesis.plausibility,
                }
            )
            if similarity > best_score:
                best_score = similarity
                best_id = hypothesis_id
        return scores, best_score, best_id, HindSightSimilarityBackend.SPECTER2.value

    backend_used = HindSightSimilarityBackend.KEYWORD.value
    for index, hypothesis in enumerate(hypotheses, start=1):
        hypothesis_id = f"hypothesis-{index}"
        similarity = semantic_similarity(
            hypothesis,
            target_paper,
            backend=HindSightSimilarityBackend.KEYWORD,
        )
        scores.append(
            {
                "hypothesis_id": hypothesis_id,
                "title": hypothesis.title,
                "cosine_similarity": round(similarity, 4),
                "plausibility": hypothesis.plausibility,
            }
        )
        if similarity > best_score:
            best_score = similarity
            best_id = hypothesis_id
    return scores, best_score, best_id, backend_used


def select_proxy_hypothesis(reconstruction: ReconstructionResult) -> PlausibleIdea:
    if not reconstruction.hypotheses:
        raise ValueError("No hypotheses available for proxy selection")
    if reconstruction.selected_proxy is not None:
        return reconstruction.selected_proxy

    order = {"high": 3, "medium": 2, "low": 1}

    def sort_key(item: PlausibleIdea) -> tuple[int, int]:
        plausibility_rank = order.get(item.plausibility.lower(), 0)
        support_count = len(item.support_refs)
        return (plausibility_rank, support_count)

    return max(reconstruction.hypotheses, key=sort_key)
