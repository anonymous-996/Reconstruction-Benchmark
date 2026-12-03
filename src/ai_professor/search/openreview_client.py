"""OpenReview forum search and PDF download."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from ai_professor.config import Settings, get_settings
from ai_professor.models.schemas import PaperRecord
from ai_professor.search.keywords import title_similarity_score

logger = logging.getLogger(__name__)

OPENREVIEW_SEARCH_URL = "https://api2.openreview.net/notes/search"
OPENREVIEW_BASE = "https://openreview.net"
MIN_TITLE_SIMILARITY = 0.8
BIBLIOGRAPHY_TITLE_MIN_SIMILARITY = 0.55
_OPENREVIEW_ID_RE = re.compile(
    r"(?:https?://)?(?:www\.)?openreview\.net/(?:forum|pdf)\?id=([A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_OPENREVIEW_PAPER_ID_RE = re.compile(r"^openreview:([A-Za-z0-9_-]+)$", re.IGNORECASE)


def _content_value(content: dict[str, Any], key: str) -> str:
    raw = content.get(key)
    if isinstance(raw, dict):
        value = raw.get("value")
        return str(value).strip() if value is not None else ""
    if raw is None:
        return ""
    return str(raw).strip()


def _authors_from_openreview_content(content: dict[str, Any]) -> list[str]:
    raw = content.get("authors")
    if isinstance(raw, dict):
        value = raw.get("value")
        if isinstance(value, list):
            return [str(name).strip() for name in value if str(name).strip()]
        if value is not None:
            text = str(value).strip()
            return [text] if text else []
    if isinstance(raw, list):
        return [str(name).strip() for name in raw if str(name).strip()]
    return []


def _venue_from_note(note: dict[str, Any], content: dict[str, Any]) -> str | None:
    venue = _content_value(content, "venue")
    if venue:
        return venue
    invitation = note.get("invitation")
    if invitation:
        return str(invitation).split("/")[0]
    return None


def _record_from_openreview_note(note: dict[str, Any]) -> PaperRecord | None:
    content = note.get("content")
    if not isinstance(content, dict):
        return None
    title = _content_value(content, "title")
    if not title:
        return None

    forum_id = str(note.get("forum") or note.get("id") or "").strip()
    paper_id = f"openreview:{forum_id}" if forum_id else f"openreview:{title[:40]}"
    abstract = _content_value(content, "abstract")
    url = f"{OPENREVIEW_BASE}/forum?id={forum_id}" if forum_id else None
    year = None
    cdate = note.get("cdate") or note.get("pdate")
    if isinstance(cdate, (int, float)) and cdate > 0:
        year = str(int(cdate) // 1000)[:4]

    return PaperRecord(
        paper_id=paper_id,
        title=title,
        abstract=abstract,
        authors=_authors_from_openreview_content(content),
        published=year,
        url=url,
        source="openreview",
        venue=_venue_from_note(note, content),
    )


def openreview_forum_id(record: PaperRecord | None = None, text: str = "") -> str | None:
    if record is not None:
        match = _OPENREVIEW_PAPER_ID_RE.match(record.paper_id)
        if match:
            return match.group(1)
        for candidate in (record.url or "",):
            found = openreview_forum_id(text=candidate)
            if found:
                return found
    if not text:
        return None
    match = _OPENREVIEW_PAPER_ID_RE.match(text.strip())
    if match:
        return match.group(1)
    match = _OPENREVIEW_ID_RE.search(text)
    if match:
        return match.group(1)
    return None


def _pdf_path_from_note(note: dict[str, Any]) -> str | None:
    content = note.get("content")
    if not isinstance(content, dict):
        return None
    for key in ("pdf", "originally_submitted_PDF"):
        value = _content_value(content, key)
        if value.startswith("/"):
            return value
    return None


def search_openreview_by_title(
    title: str,
    *,
    min_similarity: float = MIN_TITLE_SIMILARITY,
    settings: Settings | None = None,
) -> PaperRecord | None:
    settings = settings or get_settings()
    if not settings.openreview_enabled:
        return None

    query = title.strip()
    if not query:
        return None

    # Do not pass source=forum: that filter returns zero hits for many recent
    # ICML/ICLR submissions that are still indexed under the default search.
    try:
        response = httpx.get(
            OPENREVIEW_SEARCH_URL,
            params={"term": query, "limit": 10},
            headers={"User-Agent": "AI-Professor/0.1.0"},
            timeout=30.0,
            follow_redirects=True,
            proxy=settings.proxy_url,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.debug("OpenReview title search failed for %s: %s", query, exc)
        return None

    ranked: list[tuple[float, PaperRecord]] = []
    for note in response.json().get("notes") or []:
        if not isinstance(note, dict):
            continue
        record = _record_from_openreview_note(note)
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


def download_openreview_pdf_bytes(
    forum_id: str,
    *,
    settings: Settings | None = None,
    pdf_path: str | None = None,
) -> bytes | None:
    """Download a submission PDF by OpenReview forum id.

    OpenReview may return 403 (browser challenge) from some IPs; callers should
    fall back to author mirrors / arXiv when this returns None.
    """
    settings = settings or get_settings()
    forum_id = forum_id.strip()
    if not forum_id:
        return None

    candidates: list[str] = [f"{OPENREVIEW_BASE}/pdf?id={forum_id}"]
    if pdf_path:
        path = pdf_path if pdf_path.startswith("/") else f"/{pdf_path}"
        candidates.append(f"{OPENREVIEW_BASE}{path}")
    else:
        # Resolve path from search metadata when available.
        try:
            response = httpx.get(
                OPENREVIEW_SEARCH_URL,
                params={"term": forum_id, "limit": 5},
                headers={"User-Agent": "AI-Professor/0.1.0"},
                timeout=30.0,
                follow_redirects=True,
                proxy=settings.proxy_url,
            )
            response.raise_for_status()
            for note in response.json().get("notes") or []:
                if not isinstance(note, dict):
                    continue
                note_id = str(note.get("forum") or note.get("id") or "")
                if note_id != forum_id:
                    continue
                path = _pdf_path_from_note(note)
                if path:
                    candidates.append(f"{OPENREVIEW_BASE}{path}")
                break
        except httpx.HTTPError as exc:
            logger.debug("OpenReview PDF metadata lookup failed for %s: %s", forum_id, exc)

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "application/pdf,*/*;q=0.8",
        "Referer": f"{OPENREVIEW_BASE}/forum?id={forum_id}",
    }
    if settings.openreview_cookie:
        headers["Cookie"] = settings.openreview_cookie.strip()

    for url in candidates:
        try:
            response = httpx.get(
                url,
                headers=headers,
                timeout=60.0,
                follow_redirects=True,
                proxy=settings.proxy_url,
            )
            if response.status_code != 200:
                logger.debug(
                    "OpenReview PDF HTTP %s for %s", response.status_code, url
                )
                continue
            if not response.content.startswith(b"%PDF"):
                logger.debug("OpenReview PDF response was not a PDF for %s", url)
                continue
            return response.content
        except httpx.HTTPError as exc:
            logger.debug("OpenReview PDF download failed for %s: %s", url, exc)
    logger.warning(
        "Could not download OpenReview PDF for %s (often a browser challenge). "
        "Set OPENREVIEW_COOKIE from a logged-in browser session, or upload the PDF.",
        forum_id,
    )
    return None
