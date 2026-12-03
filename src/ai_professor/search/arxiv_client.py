"""ArXiv search and paper lookup."""

from __future__ import annotations

import logging
import re
import threading
import time
from datetime import date, datetime

import arxiv
from arxiv import HTTPError

from ai_professor.models.schemas import PaperRecord
from ai_professor.search.circuit_breaker import CircuitBreaker
from ai_professor.search.keywords import (
    extract_keywords,
    keyword_overlap_score,
    title_similarity_score,
)

logger = logging.getLogger(__name__)

MIN_TITLE_SIMILARITY = 0.8
_ARXIV_DELAY_SECONDS = 3.5
_ARXIV_MAX_RETRIES = 5
_ARXIV_PAGE_SIZE = 30
_ARXIV_CIRCUIT_COOLDOWN_SEC = 300.0

_ARXIV_ID = r"(\d{4}\.\d{4,5}(?:v\d+)?)"
_ARXIV_OLD_ID = r"([a-z\-]+/\d{7})"
_ARXIV_URL = re.compile(
    rf"(?:https?://)?(?:www\.)?arxiv\.org/(?:abs|pdf)/(?P<id>{_ARXIV_ID}|{_ARXIV_OLD_ID})(?:\.pdf)?",
    re.IGNORECASE,
)
_ARXIV_PREFIX = re.compile(rf"^arxiv:{_ARXIV_ID}$", re.IGNORECASE)
_ARXIV_BARE = re.compile(rf"^{_ARXIV_ID}$", re.IGNORECASE)
_ARXIV_ID_IN_TEXT = re.compile(rf"arxiv[:\s]*{_ARXIV_ID}", re.IGNORECASE)
_ARXIV_MARGIN_DATE = re.compile(
    rf"arxiv[:\s]*{_ARXIV_ID}"
    r"(?:\s*\[[^\]]+\])?"
    r"\s*(\d{1,2})\s+"
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+(\d{4})",
    re.IGNORECASE,
)

_client_lock = threading.Lock()
_arxiv_client: arxiv.Client | None = None
_circuit = CircuitBreaker(cooldown_seconds=_ARXIV_CIRCUIT_COOLDOWN_SEC)


class ArxivRateLimitError(RuntimeError):
    """Raised when ArXiv keeps returning HTTP 429 after retries."""


def _get_client() -> arxiv.Client:
    global _arxiv_client
    if _arxiv_client is None:
        _arxiv_client = arxiv.Client(
            page_size=_ARXIV_PAGE_SIZE,
            delay_seconds=_ARXIV_DELAY_SECONDS,
            num_retries=1,
        )
    return _arxiv_client


def _backoff_seconds(attempt: int) -> float:
    return min(3.0 * (2**attempt), 45.0)


def _run_search(
    search: arxiv.Search,
    *,
    raise_on_rate_limit: bool = False,
) -> list[arxiv.Result]:
    if _circuit.is_open:
        logger.warning("ArXiv circuit open; skipping request.")
        if raise_on_rate_limit:
            raise ArxivRateLimitError(
                "ArXiv is temporarily rate-limited. Try again later or upload the PDF."
            )
        return []

    last_error: HTTPError | None = None
    for attempt in range(_ARXIV_MAX_RETRIES):
        try:
            with _client_lock:
                results = list(_get_client().results(search))
            _circuit.record_success()
            return results
        except HTTPError as exc:
            last_error = exc
            if exc.status == 429 and attempt + 1 < _ARXIV_MAX_RETRIES:
                wait = _backoff_seconds(attempt)
                logger.warning(
                    "ArXiv rate limited (429). Retrying in %.1fs (attempt %d/%d).",
                    wait,
                    attempt + 1,
                    _ARXIV_MAX_RETRIES,
                )
                time.sleep(wait)
                continue
            break
        except arxiv.ArxivError as exc:
            logger.warning("ArXiv request failed: %s", exc)
            _circuit.record_failure()
            return []

    if last_error is not None:
        if last_error.status == 429:
            logger.warning("ArXiv rate limited (429) after %d attempts.", _ARXIV_MAX_RETRIES)
            _circuit.record_failure()
            if raise_on_rate_limit:
                raise ArxivRateLimitError(
                    "ArXiv is temporarily rate-limited. Try again later or upload the PDF."
                ) from last_error
            return []
        logger.warning("ArXiv request failed with HTTP %d.", last_error.status)

    _circuit.record_failure()
    return []


def _safe_text(value: str | None) -> str:
    return (value or "").strip()


def extract_arxiv_id_from_text(text: str) -> str | None:
    match = _ARXIV_ID_IN_TEXT.search(text)
    if not match:
        return None
    return match.group(1)


def extract_arxiv_margin_publication_date(text: str) -> date | None:
    match = _ARXIV_MARGIN_DATE.search(text)
    if not match:
        return None
    day_text = match.group(2)
    month_text = match.group(3)
    year_text = match.group(4)
    for fmt in ("%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(f"{day_text} {month_text} {year_text}", fmt).date()
        except ValueError:
            continue
    return None


def publication_date_from_arxiv_text(text: str) -> date | None:
    margin_date = extract_arxiv_margin_publication_date(text)
    if margin_date is not None:
        return margin_date

    arxiv_id = extract_arxiv_id_from_text(text)
    if arxiv_id is None:
        return None

    try:
        record = fetch_arxiv_paper(arxiv_id)
    except (ValueError, ArxivRateLimitError):
        return None

    if not record.published:
        return None
    from ai_professor.search.dates import parse_publication_date

    return parse_publication_date(record.published)


def _paper_record_from_result(result: arxiv.Result) -> PaperRecord:
    return PaperRecord(
        paper_id=f"arxiv:{result.get_short_id()}",
        title=_safe_text(result.title),
        abstract=_safe_text(result.summary),
        authors=[author.name for author in result.authors if author.name],
        published=result.published.date().isoformat() if result.published else None,
        url=result.entry_id,
        source="arxiv",
    )


def normalize_arxiv_id(seed_paper: str) -> str:
    text = seed_paper.strip().replace(" ", "")
    if match := _ARXIV_URL.search(text):
        return match.group("id")
    if match := _ARXIV_PREFIX.match(text):
        return match.group(1)
    if match := _ARXIV_BARE.match(text):
        return match.group(1)
    old_format = re.compile(rf"^{_ARXIV_OLD_ID}$", re.IGNORECASE)
    if match := old_format.match(text):
        return match.group(1)
    raise ValueError(
        f"Invalid arXiv id '{seed_paper}'. "
        "Expected arxiv:2401.12345, 2401.12345, or https://arxiv.org/abs/2401.12345"
    )


def fetch_arxiv_paper(arxiv_id: str) -> PaperRecord:
    search = arxiv.Search(id_list=[normalize_arxiv_id(arxiv_id)])
    results = _run_search(search, raise_on_rate_limit=True)
    if not results:
        raise ValueError(f"ArXiv paper not found: {arxiv_id}")
    return _paper_record_from_result(results[0])


def search_arxiv(
    query_keywords: list[str],
    *,
    max_results: int = 20,
) -> list[PaperRecord]:
    query = " OR ".join(query_keywords[:12]) or "machine learning"
    search = arxiv.Search(
        query=f"all:{query}",
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    scored: list[tuple[float, PaperRecord]] = []
    for result in _run_search(search):
        record = _paper_record_from_result(result)
        score = keyword_overlap_score(query_keywords, record.title, record.abstract)
        scored.append((score, record))
    scored.sort(key=lambda item: item[0], reverse=True)
    records = []
    for score, record in scored:
        record.relevance_score = score
        records.append(record)
    return records


def build_query_from_text(*texts: str) -> list[str]:
    return extract_keywords(*texts)


def search_arxiv_by_title(title: str, *, max_results: int = 5) -> list[PaperRecord]:
    escaped = title.replace('"', "")
    search = arxiv.Search(
        query=f'ti:"{escaped}"',
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    return [_paper_record_from_result(result) for result in _run_search(search)]


def _best_title_match(query: str, candidates: list[PaperRecord]) -> PaperRecord | None:
    scored = [
        (title_similarity_score(query, record.title), record)
        for record in candidates
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return None
    best_score, best_record = scored[0]
    if best_score < MIN_TITLE_SIMILARITY:
        return None
    return best_record


def looks_like_arxiv_query(text: str) -> bool:
    try:
        normalize_arxiv_id(text)
        return True
    except ValueError:
        return False


def resolve_arxiv_seed_paper(query: str) -> PaperRecord:
    text = query.strip()
    if not text:
        raise ValueError("Seed paper query is required")
    if looks_like_arxiv_query(text):
        return fetch_arxiv_paper(text)

    title_matches = search_arxiv_by_title(text, max_results=5)
    if match := _best_title_match(text, title_matches):
        return match

    keyword_matches = search_arxiv(
        extract_keywords(text),
        max_results=10,
    )
    if match := _best_title_match(text, keyword_matches):
        return match

    raise ValueError(
        f"No matching paper found for '{query}'. "
        "Upload the PDF or text file, or provide an exact title, DOI, or repository ID."
    )


_ARXIV_DOI_RE = re.compile(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", re.IGNORECASE)
_ARXIV_VERSION_RE = re.compile(r"v\d+$", re.IGNORECASE)


def _base_arxiv_id(arxiv_id: str) -> str:
    return _ARXIV_VERSION_RE.sub("", arxiv_id.strip())


def arxiv_id_from_paper(record: PaperRecord, seed_query: str = "") -> str | None:
    paper_id = record.paper_id
    if paper_id.startswith("arxiv:"):
        return _base_arxiv_id(paper_id[6:])
    if paper_id.startswith("doi:"):
        match = _ARXIV_DOI_RE.search(paper_id[4:])
        if match:
            return match.group(1)
    for text in (seed_query, record.url or ""):
        if not text:
            continue
        if looks_like_arxiv_query(text):
            try:
                return _base_arxiv_id(normalize_arxiv_id(text))
            except ValueError:
                continue
        extracted = extract_arxiv_id_from_text(text)
        if extracted:
            return _base_arxiv_id(extracted)
    return None


def download_arxiv_pdf_bytes(arxiv_id: str) -> bytes | None:
    import httpx

    search = arxiv.Search(id_list=[normalize_arxiv_id(arxiv_id)])
    try:
        results = _run_search(search, raise_on_rate_limit=True)
    except ArxivRateLimitError:
        logger.warning("ArXiv rate limited while downloading PDF for %s", arxiv_id)
        return None
    if not results:
        return None
    pdf_url = results[0].pdf_url
    if not pdf_url:
        return None
    try:
        response = httpx.get(pdf_url, timeout=60.0, follow_redirects=True)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Failed to download arXiv PDF for %s: %s", arxiv_id, exc)
        return None
    return response.content
