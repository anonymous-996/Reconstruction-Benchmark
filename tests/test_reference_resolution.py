"""Tests for bibliography resolution and cache."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_professor.models.schemas import PaperRecord
from ai_professor.search.reference_resolution import resolve_reference_query
from ai_professor.search.reference_resolution_cache import (
    ReferenceResolutionCache,
    reset_reference_resolution_cache,
)


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("REFERENCE_RESOLUTION_CACHE_ENABLED", "true")
    monkeypatch.setenv("REFERENCE_RESOLUTION_DELAY_SEC", "0")
    monkeypatch.setenv("DATA_OUTPUT_DIR", str(tmp_path))
    reset_reference_resolution_cache()
    yield tmp_path
    reset_reference_resolution_cache()


def test_reference_resolution_cache_roundtrip(cache_dir: Path) -> None:
    cache = ReferenceResolutionCache(cache_dir / "cache.json")
    record = PaperRecord(
        paper_id="arxiv:1234.56789",
        title="Cached Paper",
        abstract="abstract",
        published="2020-01-01",
        source="arxiv",
    )
    cache.set("Some raw citation", record)
    loaded = cache.get("Some raw citation")
    assert loaded is not None
    assert loaded.title == "Cached Paper"


def test_resolve_reference_query_uses_cache(
    cache_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = PaperRecord(
        paper_id="arxiv:1706.05394",
        title="A closer look at memorization in deep networks",
        abstract="",
        published="2017-06-16",
        source="arxiv",
    )
    calls = {"count": 0}

    def fake_arxiv(_text: str) -> PaperRecord:
        calls["count"] += 1
        return record

    monkeypatch.setattr(
        "ai_professor.search.reference_resolution._resolve_via_extracted_arxiv",
        fake_arxiv,
    )
    query = (
        "Arpit, D. A closer look at memorization in deep networks, 2017. "
        "URL https: //arxiv.org/abs/1706.05394."
    )
    first = resolve_reference_query(query)
    second = resolve_reference_query(query)
    assert first.paper_id == "arxiv:1706.05394"
    assert second.paper_id == "arxiv:1706.05394"
    assert calls["count"] == 1
