"""OpenAlex work lookup, search, and bibliography extraction."""

from __future__ import annotations

import logging
from datetime import date
from urllib.parse import quote

import httpx

from ai_professor.config import Settings, get_settings
from ai_professor.models.schemas import PaperRecord
from ai_professor.search.dates import is_before_cutoff
from ai_professor.search.keywords import title_similarity_score

logger = logging.getLogger(__name__)

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
MIN_TITLE_SIMILARITY = 0.8
BIBLIOGRAPHY_TITLE_MIN_SIMILARITY = 0.55
_REFERENCE_BATCH_SIZE = 50


def _openalex_params(settings: Settings | None = None) -> dict[str, str]:
    settings = settings or get_settings()
    params: dict[str, str] = {}
    if settings.openalex_email:
        params["mailto"] = settings.openalex_email
    return params


def _openalex_headers(settings: Settings | None = None) -> dict[str, str]:
    settings = settings or get_settings()
    headers = {"User-Agent": "AI-Professor/0.1.0 (mailto:openalex@example.com)"}
    if settings.openalex_api_key:
        headers["Authorization"] = f"Bearer {settings.openalex_api_key}"
    return headers


def _openalex_id_from_url(url: str) -> str:
    return url.rstrip("/").rsplit("/", 1)[-1]


def _doi_from_openalex_work(work: dict) -> str | None:
    raw = str(work.get("doi") or "").strip()
    if not raw:
        return None
    return raw.removeprefix("https://doi.org/").removeprefix("http://doi.org/")


def _published_from_openalex_work(work: dict) -> str | None:
    year = work.get("publication_year")
    if year is not None:
        return str(year)
    date = work.get("publication_date")
    if date:
        return str(date)
    return None


def _authors_from_openalex_work(work: dict) -> list[str]:
    names: list[str] = []
    for authorship in work.get("authorships") or []:
        author = authorship.get("author") if isinstance(authorship, dict) else None
        if not isinstance(author, dict):
            continue
        name = str(author.get("display_name") or "").strip()
        if name:
            names.append(name)
    return names


def _record_from_openalex_work(work: dict) -> PaperRecord | None:
    title = str(work.get("display_name") or work.get("title") or "").strip()
    if not title:
        return None

    doi = _doi_from_openalex_work(work)
    openalex_id = _openalex_id_from_url(str(work.get("id") or ""))
    ids = work.get("ids") if isinstance(work.get("ids"), dict) else {}
    arxiv_id = ids.get("arxiv") if isinstance(ids, dict) else None
    if isinstance(arxiv_id, str) and arxiv_id.startswith("https://arxiv.org/abs/"):
        arxiv_id = arxiv_id.rsplit("/", 1)[-1]

    if doi:
        paper_id = f"doi:{doi}"
    elif arxiv_id:
        paper_id = f"arxiv:{arxiv_id}"
    elif openalex_id:
        paper_id = f"openalex:{openalex_id}"
    else:
        paper_id = f"openalex:{openalex_id or title[:40]}"

    primary_location = work.get("primary_location") if isinstance(work.get("primary_location"), dict) else {}
    source = primary_location.get("source") if isinstance(primary_location, dict) else {}
    venue = source.get("display_name") if isinstance(source, dict) else None
    url = primary_location.get("landing_page_url") if isinstance(primary_location, dict) else None
    if not url and doi:
        url = f"https://doi.org/{doi}"

    abstract = ""
    inverted = work.get("abstract_inverted_index")
    if isinstance(inverted, dict) and inverted:
        positions: list[int] = [
            pos
            for pos_list in inverted.values()
            if isinstance(pos_list, list)
            for pos in pos_list
            if isinstance(pos, int)
        ]
        if positions:
            words: list[str] = [""] * (max(positions) + 1)
            for word, pos_list in inverted.items():
                if not isinstance(pos_list, list):
                    continue
                for pos in pos_list:
                    if isinstance(pos, int) and 0 <= pos < len(words):
                        words[pos] = str(word)
            abstract = " ".join(word for word in words if word)

    citation_count = work.get("cited_by_count")
    return PaperRecord(
        paper_id=paper_id,
        title=title,
        abstract=abstract,
        authors=_authors_from_openalex_work(work),
        published=_published_from_openalex_work(work),
        url=url,
        source="openalex",
        citation_count=int(citation_count) if citation_count is not None else None,
        venue=str(venue) if venue else None,
    )


def fetch_openalex_work(
    lookup: str,
    *,
    settings: Settings | None = None,
) -> PaperRecord | None:
    settings = settings or get_settings()
    if not settings.openalex_enabled:
        return None

    text = lookup.strip()
    if not text:
        return None

    if text.startswith("doi:"):
        text = f"https://doi.org/{text[4:]}"
    elif text.startswith("openalex:"):
        text = f"https://openalex.org/{text[9:]}"
    elif text.startswith("10.") and "/" in text:
        text = f"https://doi.org/{text}"

    encoded = quote(text, safe=":/?=&")
    try:
        response = httpx.get(
            f"{OPENALEX_WORKS_URL}/{encoded}",
            params=_openalex_params(settings),
            headers=_openalex_headers(settings),
            timeout=30.0,
            follow_redirects=True,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.debug("OpenAlex work lookup failed for %s: %s", lookup, exc)
        return None

    work = response.json()
    if not isinstance(work, dict):
        return None
    return _record_from_openalex_work(work)


def search_openalex_by_title(
    title: str,
    *,
    min_similarity: float = MIN_TITLE_SIMILARITY,
    settings: Settings | None = None,
) -> PaperRecord | None:
    settings = settings or get_settings()
    if not settings.openalex_enabled:
        return None

    query = title.strip()
    if not query:
        return None

    try:
        response = httpx.get(
            OPENALEX_WORKS_URL,
            params={
                "search": query,
                "per-page": 10,
                **_openalex_params(settings),
            },
            headers=_openalex_headers(settings),
            timeout=30.0,
            follow_redirects=True,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.debug("OpenAlex title search failed for %s: %s", query, exc)
        return None

    results = response.json().get("results") or []
    ranked: list[tuple[float, PaperRecord]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        record = _record_from_openalex_work(item)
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


def _format_openalex_reference(work: dict) -> str:
    title = str(work.get("display_name") or work.get("title") or "").strip()
    if not title:
        return ""
    authors = _authors_from_openalex_work(work)
    year = work.get("publication_year")
    doi = _doi_from_openalex_work(work)
    parts: list[str] = []
    if authors:
        parts.append(", ".join(authors[:6]))
    parts.append(title)
    if year:
        parts.append(str(year))
    if doi:
        parts.append(f"doi:{doi}")
    return ", ".join(parts)


def _referenced_openalex_ids(lookup: str, *, settings: Settings, limit: int = 500) -> list[str]:
    if lookup.startswith("doi:"):
        lookup_url = f"https://doi.org/{lookup[4:]}"
    elif lookup.startswith("openalex:"):
        lookup_url = f"https://openalex.org/{lookup[9:]}"
    else:
        lookup_url = lookup

    encoded = quote(lookup_url, safe=":/?=&")
    try:
        response = httpx.get(
            f"{OPENALEX_WORKS_URL}/{encoded}",
            params={
                "select": "referenced_works",
                **_openalex_params(settings),
            },
            headers=_openalex_headers(settings),
            timeout=30.0,
            follow_redirects=True,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.debug("OpenAlex referenced works lookup failed for %s: %s", lookup, exc)
        return []

    payload = response.json()
    if not isinstance(payload, dict):
        return []
    referenced_urls = payload.get("referenced_works") or []
    return [
        _openalex_id_from_url(str(url))
        for url in referenced_urls[:limit]
        if str(url).strip()
    ]


def _fetch_openalex_work_batches(
    referenced_ids: list[str],
    *,
    settings: Settings,
    select: str,
) -> list[dict]:
    works: list[dict] = []
    for offset in range(0, len(referenced_ids), _REFERENCE_BATCH_SIZE):
        batch = referenced_ids[offset : offset + _REFERENCE_BATCH_SIZE]
        filter_value = "|".join(batch)
        try:
            batch_response = httpx.get(
                OPENALEX_WORKS_URL,
                params={
                    "filter": f"openalex:{filter_value}",
                    "per-page": len(batch),
                    "select": select,
                    **_openalex_params(settings),
                },
                headers=_openalex_headers(settings),
                timeout=30.0,
                follow_redirects=True,
            )
            batch_response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.debug("OpenAlex reference batch lookup failed: %s", exc)
            continue
        for item in batch_response.json().get("results") or []:
            if isinstance(item, dict):
                works.append(item)
    return works


def count_openalex_step_a_visible(
    lookup: str,
    *,
    cutoff: date,
    settings: Settings | None = None,
    limit: int = 500,
) -> int | None:
    settings = settings or get_settings()
    if not settings.openalex_enabled:
        return None

    referenced_ids = _referenced_openalex_ids(lookup, settings=settings, limit=limit)
    if not referenced_ids:
        return None

    works = _fetch_openalex_work_batches(
        referenced_ids,
        settings=settings,
        select="publication_year,publication_date",
    )
    if not works:
        return None

    visible = 0
    for work in works:
        published = work.get("publication_date") or work.get("publication_year")
        if published is None:
            continue
        if is_before_cutoff(str(published), cutoff):
            visible += 1
    return visible


def fetch_openalex_reference_strings(
    lookup: str,
    *,
    settings: Settings | None = None,
    limit: int = 500,
) -> list[str]:
    settings = settings or get_settings()
    if not settings.openalex_enabled:
        return []

    referenced_ids = _referenced_openalex_ids(lookup, settings=settings, limit=limit)
    if not referenced_ids:
        return []

    queries: list[str] = []
    for item in _fetch_openalex_work_batches(
        referenced_ids,
        settings=settings,
        select="display_name,authorships,publication_year,doi",
    ):
        formatted = _format_openalex_reference(item)
        if formatted:
            queries.append(formatted)
    return queries
