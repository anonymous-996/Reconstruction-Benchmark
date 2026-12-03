"""Tests for local paper upload and seed resolution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_professor.config import Settings
from ai_professor.search.local_paper import (
    LOCAL_PREFIX,
    is_local_paper_ref,
    resolve_local_paper,
    save_uploaded_paper,
)
from ai_professor.search.seed_paper import combine_seed_papers, resolve_seed_paper


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("DATA_OUTPUT_DIR", str(tmp_path / "data"))
    return Settings(
        openrouter_api_key="test-key",
        data_output_dir=tmp_path / "data",
    )


def test_parse_text_upload_and_resolve(settings: Settings) -> None:
    content = b"""AdaDPO: Self-Adaptive Direct Preference Optimization

Abstract
We propose AdaDPO, a method that adapts preference optimization to each example.
This enables better alignment with fewer samples and lower compute cost.
"""
    record = save_uploaded_paper(content, "adadpo.txt", settings)
    assert record.source == "local"
    assert record.paper_id.startswith(LOCAL_PREFIX)
    assert "AdaDPO" in record.title
    assert "preference optimization" in record.abstract.lower()

    resolved = resolve_local_paper(record.paper_id, settings)
    assert resolved.title == record.title
    assert resolved.abstract == record.abstract


def test_resolve_seed_paper_local_ref(settings: Settings) -> None:
    content = b"Title Line\n\nAbstract\nLocal paper body with enough text to pass validation checks."
    record = save_uploaded_paper(content, "local-paper.md", settings)
    resolved = resolve_seed_paper(record.paper_id)
    assert resolved.paper_id == record.paper_id
    assert resolved.source == "local"


def test_combine_seed_papers_merges_multiple_uploads(settings: Settings) -> None:
    first = save_uploaded_paper(
        b"First Paper\n\nAbstract\nFirst abstract with enough detail to be useful.",
        "first.txt",
        settings,
    )
    second = save_uploaded_paper(
        b"Second Paper\n\nAbstract\nSecond abstract with enough detail to be useful.",
        "second.txt",
        settings,
    )

    combined = combine_seed_papers([first.paper_id, second.paper_id], settings)

    assert combined.source == "multi"
    assert combined.title == "2 seed papers"
    assert first.title in combined.abstract
    assert second.title in combined.abstract


def test_missing_local_upload_raises(settings: Settings) -> None:
    with pytest.raises(ValueError, match="Uploaded paper not found"):
        resolve_local_paper(f"{LOCAL_PREFIX}missing-id", settings)


def test_resolve_local_paper_file(settings: Settings) -> None:
    from ai_professor.search.local_paper import local_paper_id, resolve_local_paper_file

    content = b"Title\n\nAbstract\nUploaded paper body with enough text to pass validation checks."
    record = save_uploaded_paper(content, "sample.txt", settings)
    upload_id = local_paper_id(record.paper_id)
    file_path, filename = resolve_local_paper_file(upload_id, settings)
    assert filename == "sample.txt"
    assert file_path.is_file()
    assert file_path.read_bytes() == content


def test_is_local_paper_ref() -> None:
    assert is_local_paper_ref("local:abc123")
    assert not is_local_paper_ref("arxiv:2401.12345")


def test_guess_title_skips_journal_metadata(settings: Settings) -> None:
    content = b"""Nature Catalysis | Volume 8 | September 2025 | 891-904
Atomic-scale active-site sampling for heterogeneous catalysis

Abstract
We present a dataset and workflow for sampling catalytic active sites.
"""
    record = save_uploaded_paper(content, "catalysis-paper.txt", settings)
    assert "Nature Catalysis" not in record.title
    assert "Atomic-scale active-site sampling" in record.title


def test_guess_title_prefers_filename_over_body_fragment() -> None:
    from ai_professor.search.local_paper import _guess_title, _title_from_filename

    content = """Science journal header line
Author One, Author Two

stant increases from ~10 ps to ~1.7 ns for samples

Abstract
Heterogeneous catalysts that contain bimetallic nanoparticles may undergo segregation.
"""
    filename = "Tao et al-2008-Reaction-Driven Restructuring of Rh-Pd and Pt-Pd Core-Shell Nanoparticles.pdf"
    title = _guess_title(content, filename)
    filename_title = _title_from_filename(filename)
    assert "stant increases" not in title
    assert title == filename_title
    assert "Reaction Driven Restructuring" in title
    assert "Rh Pd" in title


def test_rejects_page_number_noise() -> None:
    from ai_professor.search.local_paper import (
        _looks_like_page_or_citation_noise,
        _resolve_upload_title,
    )

    assert _looks_like_page_or_citation_noise("918 932..934")
    assert _looks_like_page_or_citation_noise("932-934")

    content = "918 932..934\n\nAbstract\nBimetallic nanoparticle catalysts were studied in situ."
    filename = "Tao et al-2008-Reaction-Driven Restructuring of Rh-Pd and Pt-Pd Core-Shell Nanoparticles.pdf"
    title = _resolve_upload_title(content, filename, suffix=".pdf", pdf_reader=None)
    assert title == "Reaction Driven Restructuring of Rh Pd and Pt Pd Core Shell Nanoparticles"
    assert "932" not in title


def test_pdf_upload_quick_path_uses_fewer_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_professor.search import local_paper as lp

    calls: list[int | None] = []

    def fake_extract(reader, *, max_pages: int | None = None) -> str:
        calls.append(max_pages)
        if max_pages == lp.UPLOAD_PDF_QUICK_PAGE_LIMIT:
            return "Short body without a real abstract section."
        return "x" * 120

    monkeypatch.setattr(lp, "_extract_pdf_text_from_reader", fake_extract)
    monkeypatch.setattr(lp, "_extract_abstract", lambda _text: "short")

    class FakeReader:
        pages = [object()] * 40

    lp._extract_pdf_text_for_upload_reader(FakeReader(), quick=True)
    assert calls == [lp.UPLOAD_PDF_QUICK_PAGE_LIMIT, lp.UPLOAD_PDF_QUICK_EXTENDED_PAGE_LIMIT]


def test_pdf_upload_extends_to_ten_pages_not_full_document(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_professor.search import local_paper as lp

    calls: list[int | None] = []

    def fake_extract(reader, *, max_pages: int | None = None) -> str:
        calls.append(max_pages)
        if max_pages == lp.UPLOAD_PDF_PAGE_LIMIT:
            return "Short body without a real abstract section."
        return "x" * 120

    monkeypatch.setattr(lp, "_extract_pdf_text_from_reader", fake_extract)
    monkeypatch.setattr(lp, "_extract_abstract", lambda _text: "short")

    class FakeReader:
        pages = [object()] * 40

    lp._extract_pdf_text_for_upload_reader(FakeReader())
    assert calls == [lp.UPLOAD_PDF_PAGE_LIMIT, lp.UPLOAD_PDF_EXTENDED_PAGE_LIMIT]
