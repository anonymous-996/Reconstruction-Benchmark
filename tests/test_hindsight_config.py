"""Tests for HindSight similarity backend configuration."""

from ai_professor.config import Settings
from ai_professor.models.enums import HindSightSimilarityBackend


def test_effective_threshold_defaults_to_specter2_value(monkeypatch) -> None:
    monkeypatch.delenv("HINDSIGHT_SIMILARITY_THRESHOLD", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("HINDSIGHT_SIMILARITY_BACKEND", "specter2")
    settings = Settings()
    assert settings.hindsight_similarity_backend == HindSightSimilarityBackend.SPECTER2
    assert settings.effective_hindsight_similarity_threshold == 0.9


def test_effective_threshold_defaults_to_keyword_value(monkeypatch) -> None:
    monkeypatch.delenv("HINDSIGHT_SIMILARITY_THRESHOLD", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("HINDSIGHT_SIMILARITY_BACKEND", "keyword")
    settings = Settings()
    assert settings.effective_hindsight_similarity_threshold == 0.35
