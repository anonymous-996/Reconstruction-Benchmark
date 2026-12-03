"""Tests for HindSight embedding utilities."""

import numpy as np

from ai_professor.evaluation.embedding import EmbeddingCache, l2_normalize


def test_l2_normalize_unit_length() -> None:
    vector = np.array([3.0, 4.0], dtype=np.float32)
    normalized = l2_normalize(vector)
    assert np.isclose(float(np.linalg.norm(normalized)), 1.0)


def test_embedding_cache_evicts_oldest_entry() -> None:
    cache = EmbeddingCache(max_size=2)
    first = np.array([1.0, 0.0], dtype=np.float32)
    second = np.array([0.0, 1.0], dtype=np.float32)
    third = np.array([1.0, 1.0], dtype=np.float32)
    cache.set("a", first)
    cache.set("b", second)
    cache.set("c", third)
    assert cache.get("a") is None
    assert cache.get("b") is not None
    assert cache.get("c") is not None
