"""DBLP publication search."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from ai_professor.config import Settings, get_settings
from ai_professor.models.schemas import PaperRecord
from ai_professor.search.doi import extract_doi_candidates
from ai_professor.search.keywords import title_similarity_score

logger = logging.getLogger(__name__)

DBLP_SEARCH_URL = "https://dblp.org/search/publ/api"
MIN_TITLE_SIMILARITY = 0.8
BIBLIOGRAPHY_TITLE_MIN_SIMILARITY = 0.55


def _normalize_hits(payload: dict[str, Any]) -> list[dict[str, Any]]:
    hits = ((payload.get("result") or {}).get("hits") or {}).get("hit") or []
    if isinstance(hits, dict):
        return [hits]
    if isinstance(hits, list):
        return [item for item in hits if isinstance(item, dict)]
    return []


def _authors_from_dblp_info(info: dict[str, Any]) -> list[str]:
    authors = info.get("authors") or {}
    raw = authors.get("author") if isinstance(authors, dict) else None
    if isinstance(raw, str):
        return [raw.strip()] if raw.strip() else []
    if isinstance(raw, list):
        names: list[str] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                names.append(item.strip())
            elif isinstance(item, dict):
                text = str(item.get("text") or "").strip()
                if text:
                    names.append(text)
        return names
    return []


def _record_from_dblp_hit(hit: dict[str, Any]) -> PaperRecord | None:
    info = hit.get("info")
    if not isinstance(info, dict):
        return None
    title = str(info.get("title") or "").strip()
    if not title:
        return None

    doi = str(info.get("doi") or "").strip()
    if not doi:
        for candidate in extract_doi_candidates(str(info.get("ee") or "")):
            doi = candidate
            break

    dblp_key = str(hit.get("@id") or "").strip()
    if doi:
        paper_id = f"doi:{doi}"
    elif dblp_key:
        paper_id = f"dblp:{dblp_key}"
    else:
        paper_id = f"dblp:{title[:40]}"

    url = str(info.get("url") or info.get("ee") or "").strip() or None
    year = info.get("year")
    venue = info.get("venue")
    return PaperRecord(
        paper_id=paper_id,
        title=title,
        abstract="",
        authors=_authors_from_dblp_info(info),
        published=str(year) if year else None,
        url=url,
        source="dblp",
        venue=str(venue) if venue else None,
    )


def search_dblp_by_title(
    title: str,
    *,
    min_similarity: float = MIN_TITLE_SIMILARITY,
    settings: Settings | None = None,
) -> PaperRecord | None:
    settings = settings or get_settings()
    if not settings.dblp_enabled:
        return None

    query = title.strip()
    if not query:
        return None

    try:
        response = httpx.get(
            DBLP_SEARCH_URL,
            params={"q": query, "format": "json", "h": 10},
            headers={"User-Agent": "AI-Professor/0.1.0"},
            timeout=30.0,
            follow_redirects=True,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.debug("DBLP title search failed for %s: %s", query, exc)
        return None

    ranked: list[tuple[float, PaperRecord]] = []
    for hit in _normalize_hits(response.json()):
        record = _record_from_dblp_hit(hit)
        if record is None:
            continue
        ranked.append((title_similarity_score(query, record.title), record))
    if not ranked:
        return None
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    best_score, best_record = ranked[0]
    if best_score < min_similarity:
        return None
    return best_record
