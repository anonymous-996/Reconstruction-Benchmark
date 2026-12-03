"""Tests for evidence search reranking."""

import numpy as np
from unittest.mock import patch

from ai_professor.config import Settings
from ai_professor.models.enums import HindSightSimilarityBackend
from ai_professor.models.schemas import PaperRecord
from ai_professor.search.agent import SearchAgent
from ai_professor.search.rerank import rerank_papers_by_similarity


def _paper(paper_id: str, *, title: str, abstract: str, score: float = 0.0) -> PaperRecord:
    return PaperRecord(
        paper_id=paper_id,
        title=title,
        abstract=abstract,
        source="arxiv",
        relevance_score=score,
    )


class _MockEncoder:
    def __init__(self, vectors_by_text: dict[str, np.ndarray]) -> None:
        self._vectors_by_text = vectors_by_text

    def encode_texts(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vectors_by_text[text] for text in texts]

    @staticmethod
    def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
        return float(np.dot(left, right))


def test_keyword_backend_leaves_papers_unchanged() -> None:
    papers = [
        _paper("a", title="A", abstract="alpha", score=0.2),
        _paper("b", title="B", abstract="beta", score=0.8),
    ]
    result = rerank_papers_by_similarity(
        "query text",
        papers,
        backend=HindSightSimilarityBackend.KEYWORD,
    )
    assert result == papers


def test_specter2_backend_reranks_by_embedding_similarity() -> None:
    query = "gradient alignment for preference optimization"
    close = _paper("close", title="Balanced gradients", abstract="preference optimization", score=0.1)
    far = _paper("far", title="Graph neural networks", abstract="node classification", score=0.9)
    encoder = _MockEncoder(
        {
            query: np.array([1.0, 0.0], dtype=np.float32),
            f"{close.title} [SEP] {close.abstract}": np.array([0.99, 0.01], dtype=np.float32),
            f"{far.title} [SEP] {far.abstract}": np.array([0.0, 1.0], dtype=np.float32),
        }
    )
    result = rerank_papers_by_similarity(
        query,
        [far, close],
        backend=HindSightSimilarityBackend.SPECTER2,
        encoder=encoder,
    )
    assert [paper.paper_id for paper in result] == ["close", "far"]
    assert result[0].relevance_score > result[1].relevance_score


@patch("ai_professor.search.agent.search_arxiv")
@patch("ai_professor.search.agent.get_specter2_encoder")
def test_search_agent_applies_specter2_rerank_when_enabled(
    mock_get_encoder,
    mock_search_arxiv,
) -> None:
    query = "gradient alignment for preference optimization"
    close = _paper("close", title="Balanced gradients", abstract="preference optimization", score=0.1)
    far = _paper("far", title="Graph neural networks", abstract="node classification", score=0.9)
    mock_search_arxiv.return_value = [far, close]
    mock_get_encoder.return_value = _MockEncoder(
        {
            query: np.array([1.0, 0.0], dtype=np.float32),
            f"{close.title} [SEP] {close.abstract}": np.array([0.99, 0.01], dtype=np.float32),
            f"{far.title} [SEP] {far.abstract}": np.array([0.0, 1.0], dtype=np.float32),
        }
    )
    settings = Settings(
        OPENROUTER_API_KEY="test-key",
        SEMANTIC_SCHOLAR_ENABLED=False,
        EVIDENCE_SIMILARITY_BACKEND="specter2",
    )
    agent = SearchAgent(settings)
    papers = agent.find_similar_work(seed_text=query)
    assert [paper.paper_id for paper in papers] == ["close", "far"]


def test_evidence_similarity_backend_defaults_to_keyword(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("EVIDENCE_SIMILARITY_BACKEND", raising=False)
    settings = Settings()
    assert settings.evidence_similarity_backend == HindSightSimilarityBackend.KEYWORD
