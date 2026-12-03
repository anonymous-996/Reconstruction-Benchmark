"""Resolve raw bibliography strings to PaperRecord with normalization and caching."""

from __future__ import annotations

import logging
import time

from ai_professor.config import Settings, get_settings
from ai_professor.models.schemas import PaperRecord
from ai_professor.search.arxiv_client import fetch_arxiv_paper, resolve_arxiv_seed_paper
from ai_professor.search.crossref_client import (
    search_crossref_by_author_year,
    search_crossref_by_title,
)
from ai_professor.search.dblp_client import search_dblp_by_title
from ai_professor.search.openalex_client import fetch_openalex_work, search_openalex_by_title
from ai_professor.search.openreview_client import search_openreview_by_title
from ai_professor.search.doi import extract_doi_candidates
from ai_professor.search.reference_normalization import (
    extract_arxiv_id_from_text,
    normalize_reference_query,
    parse_citation_fields,
)
from ai_professor.search.reference_resolution_cache import (
    _MISSING,
    get_reference_resolution_cache,
)
from ai_professor.search.seed_paper import _resolve_via_crossref, _resolve_via_semantic_scholar
from ai_professor.search.keywords import title_similarity_score

logger = logging.getLogger(__name__)

BIBLIOGRAPHY_TITLE_MIN_SIMILARITY = 0.55
_last_lookup_at = 0.0


def _throttle_reference_lookup(settings: Settings) -> None:
    global _last_lookup_at
    delay = settings.reference_resolution_delay_sec
    if delay <= 0:
        return
    now = time.monotonic()
    elapsed = now - _last_lookup_at
    if elapsed < delay:
        time.sleep(delay - elapsed)
    _last_lookup_at = time.monotonic()


def _resolve_via_doi_candidates(text: str, settings: Settings) -> PaperRecord | None:
    for doi in extract_doi_candidates(text):
        record = _resolve_via_semantic_scholar(doi, settings)
        if record is not None:
            return record
        record = _resolve_via_crossref(doi)
        if record is not None:
            return record
        if settings.openalex_enabled:
            record = fetch_openalex_work(f"doi:{doi}", settings=settings)
            if record is not None:
                return record
    return None


def _resolve_via_openalex(text: str, settings: Settings) -> PaperRecord | None:
    if not settings.openalex_enabled:
        return None
    return search_openalex_by_title(
        text,
        min_similarity=BIBLIOGRAPHY_TITLE_MIN_SIMILARITY,
        settings=settings,
    )


def _resolve_via_dblp(text: str, settings: Settings) -> PaperRecord | None:
    if not settings.dblp_enabled:
        return None
    return search_dblp_by_title(
        text,
        min_similarity=BIBLIOGRAPHY_TITLE_MIN_SIMILARITY,
        settings=settings,
    )


def _resolve_via_openreview(text: str, settings: Settings) -> PaperRecord | None:
    if not settings.openreview_enabled:
        return None
    return search_openreview_by_title(
        text,
        min_similarity=BIBLIOGRAPHY_TITLE_MIN_SIMILARITY,
        settings=settings,
    )


def _resolve_via_extracted_arxiv(text: str) -> PaperRecord | None:
    arxiv_id = extract_arxiv_id_from_text(text)
    if not arxiv_id:
        return None
    try:
        return fetch_arxiv_paper(arxiv_id)
    except ValueError:
        return None


def _resolve_via_parsed_citation(text: str, settings: Settings) -> PaperRecord | None:
    parsed = parse_citation_fields(text)
    if parsed.title:
        record = search_crossref_by_title(
            parsed.title,
            min_similarity=BIBLIOGRAPHY_TITLE_MIN_SIMILARITY,
        )
        if record is not None:
            return record
        record = _resolve_via_semantic_scholar(parsed.title, settings)
        if record is not None and title_similarity_score(parsed.title, record.title) >= (
            BIBLIOGRAPHY_TITLE_MIN_SIMILARITY
        ):
            return record
        record = _resolve_via_openalex(parsed.title, settings)
        if record is not None:
            return record
        record = _resolve_via_dblp(parsed.title, settings)
        if record is not None:
            return record
        record = _resolve_via_openreview(parsed.title, settings)
        if record is not None:
            return record
    if parsed.first_author_family and parsed.year is not None:
        return search_crossref_by_author_year(
            parsed.first_author_family,
            parsed.year,
            title_hint=parsed.title,
            min_similarity=BIBLIOGRAPHY_TITLE_MIN_SIMILARITY,
        )
    return None


def resolve_reference_query(query: str, settings: Settings | None = None) -> PaperRecord:
    settings = settings or get_settings()
    normalized = normalize_reference_query(query)
    if not normalized:
        raise ValueError("Reference query is required")

    cache = (
        get_reference_resolution_cache(settings.data_output_dir)
        if settings.reference_resolution_cache_enabled
        else None
    )
    if cache is not None:
        cached = cache.get(normalized)
        if cached is not _MISSING:
            if cached is None:
                raise ValueError(
                    f"No matching paper found for '{query}'. "
                    "Upload the PDF or text file, or provide an exact title, DOI, or paper URL."
                )
            return cached

    record: PaperRecord | None = None
    lookup_steps = (
        lambda: _resolve_via_doi_candidates(normalized, settings),
        lambda: _resolve_via_extracted_arxiv(normalized),
        lambda: resolve_arxiv_seed_paper(normalized),
        lambda: _resolve_via_semantic_scholar(normalized, settings),
        lambda: _resolve_via_crossref(normalized),
        lambda: _resolve_via_openalex(normalized, settings),
        lambda: _resolve_via_dblp(normalized, settings),
        lambda: _resolve_via_openreview(normalized, settings),
        lambda: _resolve_via_parsed_citation(normalized, settings),
    )
    for step in lookup_steps:
        _throttle_reference_lookup(settings)
        try:
            record = step()
        except (ValueError, RuntimeError):
            record = None
        if record is not None:
            break

    if cache is not None:
        cache.set(normalized, record)
    if record is None:
        raise ValueError(
            f"No matching paper found for '{query}'. "
            "Upload the PDF or text file, or provide an exact title, DOI, or paper URL."
        )
    return record
