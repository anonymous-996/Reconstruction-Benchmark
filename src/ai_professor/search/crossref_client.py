"""Crossref DOI metadata lookup."""

from __future__ import annotations

import re
from datetime import date
from functools import lru_cache
from urllib.parse import quote

import httpx

from ai_professor.config import get_settings
from ai_professor.models.schemas import PaperRecord
from ai_professor.search.keywords import title_similarity_score

MIN_TITLE_SIMILARITY = 0.8
BIBLIOGRAPHY_TITLE_MIN_SIMILARITY = 0.55

CROSSREF_WORKS_URL = "https://api.crossref.org/works"
_JATS_TAG_RE = re.compile(r"<[^>]+>")


@lru_cache(maxsize=1)
def _crossref_user_agent() -> str:
    """User-Agent with a mailto so we hit Crossref's higher-limit polite pool.

    Cached because get_settings() re-parses .env on each call and this runs on
    every reference lookup.
    """
    try:
        email = get_settings().crossref_email
    except Exception:
        email = None
    if email:
        return f"AI-Professor/0.1.0 (mailto:{email})"
    return "AI-Professor/0.1.0"


def _crossref_headers() -> dict[str, str]:
    return {"User-Agent": _crossref_user_agent()}


def _clean_abstract(text: str) -> str:
    cleaned = _JATS_TAG_RE.sub("", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def _published_from_crossref_date_parts(date_parts: list) -> str | None:
    if not date_parts:
        return None
    nums = [int(part) for part in date_parts if part is not None]
    if not nums:
        return None
    year = nums[0]
    if len(nums) == 1:
        return str(year)
    month = nums[1]
    day = nums[2] if len(nums) > 2 else 1
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return str(year)


def fetch_crossref_doi(doi: str) -> PaperRecord | None:
    normalized = doi.strip().removeprefix("doi:").removeprefix("DOI:")
    if not normalized:
        return None
    try:
        response = httpx.get(
            f"{CROSSREF_WORKS_URL}/{quote(normalized, safe='')}",
            headers=_crossref_headers(),
            timeout=30.0,
            follow_redirects=True,
        )
        response.raise_for_status()
    except httpx.HTTPError:
        return None

    message = response.json().get("message") or {}
    titles = message.get("title") or []
    title = (titles[0] if titles else "").strip()
    if not title:
        return None

    authors: list[str] = []
    for author in message.get("author") or []:
        given = (author.get("given") or "").strip()
        family = (author.get("family") or "").strip()
        name = f"{given} {family}".strip()
        if name:
            authors.append(name)

    published = None
    issued = message.get("issued", {}).get("date-parts") or []
    if issued and issued[0]:
        published = _published_from_crossref_date_parts(issued[0])

    return PaperRecord(
        paper_id=f"doi:{normalized}",
        title=title,
        abstract=_clean_abstract(message.get("abstract") or ""),
        authors=authors,
        published=published,
        url=message.get("URL") or f"https://doi.org/{normalized}",
        source="crossref",
    )


def _record_from_crossref_message(message: dict) -> PaperRecord | None:
    doi = str(message.get("DOI") or "").strip()
    if not doi:
        return None
    return fetch_crossref_doi(doi)


def search_crossref_by_title(
    title: str,
    *,
    min_similarity: float = MIN_TITLE_SIMILARITY,
) -> PaperRecord | None:
    query = title.strip()
    if not query:
        return None
    try:
        response = httpx.get(
            CROSSREF_WORKS_URL,
            params={"query.title": query, "rows": 8},
            headers=_crossref_headers(),
            timeout=30.0,
            follow_redirects=True,
        )
        response.raise_for_status()
    except httpx.HTTPError:
        return None

    items = (response.json().get("message") or {}).get("items") or []
    ranked: list[tuple[float, PaperRecord]] = []
    for item in items:
        record = _record_from_crossref_message(item)
        if record is None:
            continue
        score = title_similarity_score(query, record.title)
        ranked.append((score, record))
    if not ranked:
        return None
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    best_score, best_record = ranked[0]
    if best_score < min_similarity:
        return None
    return best_record


def search_crossref_by_author_year(
    family_name: str,
    year: int,
    *,
    title_hint: str | None = None,
    min_similarity: float = BIBLIOGRAPHY_TITLE_MIN_SIMILARITY,
) -> PaperRecord | None:
    family = family_name.strip()
    if not family:
        return None
    params: dict[str, str | int] = {
        "query.author": family,
        "query.bibliographic": str(year),
        "rows": 20,
    }
    if title_hint:
        params["query.title"] = title_hint.strip()
    try:
        response = httpx.get(
            CROSSREF_WORKS_URL,
            params=params,
            headers=_crossref_headers(),
            timeout=30.0,
            follow_redirects=True,
        )
        response.raise_for_status()
    except httpx.HTTPError:
        return None

    items = (response.json().get("message") or {}).get("items") or []
    ranked: list[tuple[float, PaperRecord]] = []
    for item in items:
        record = _record_from_crossref_message(item)
        if record is None:
            continue
        score = 0.0
        if title_hint:
            score = title_similarity_score(title_hint, record.title)
        elif record.published and str(year) in record.published:
            score = 0.7
        else:
            score = 0.55
        ranked.append((score, record))
    if not ranked:
        return None
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    best_score, best_record = ranked[0]
    if best_score < min_similarity:
        return None
    return best_record


def fetch_crossref_reference_strings(doi: str) -> list[str]:
    normalized = doi.strip().removeprefix("doi:").removeprefix("DOI:")
    if not normalized:
        return []
    try:
        response = httpx.get(
            f"{CROSSREF_WORKS_URL}/{quote(normalized, safe='')}",
            headers=_crossref_headers(),
            timeout=30.0,
            follow_redirects=True,
        )
        response.raise_for_status()
    except httpx.HTTPError:
        return []

    message = response.json().get("message") or {}
    refs: list[str] = []
    for item in message.get("reference") or []:
        unstructured = str(item.get("unstructured") or "").strip()
        if unstructured:
            refs.append(unstructured)
        else:
            title = str(item.get("article-title") or item.get("volume-title") or "").strip()
            if title:
                refs.append(title)
    return refs
