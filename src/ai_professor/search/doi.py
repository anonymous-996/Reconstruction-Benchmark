"""DOI and publisher URL parsing for seed paper lookup."""

from __future__ import annotations

import re

DOI_BODY_RE = re.compile(r"(10\.\d{4,9}/\S+)", re.IGNORECASE)
NATURE_ARTICLE_RE = re.compile(
    r"(?:https?://)?(?:www\.)?nature\.com/articles/([a-z0-9-]+)",
    re.IGNORECASE,
)
SPRINGER_ARTICLE_RE = re.compile(
    r"(?:https?://)?(?:link\.)?springer\.com/(?:article|chapter)/(?:10\.\d{4,9}%2F|10\.\d{4,9}/)([^\s?#]+)",
    re.IGNORECASE,
)
SCIENCE_ARTICLE_RE = re.compile(
    r"(?:https?://)?(?:www\.)?science\.org/doi/(?:abs/|full/)?(10\.\d{4,9}/[^\s?#]+)",
    re.IGNORECASE,
)
DOI_ORG_RE = re.compile(
    r"(?:https?://)?(?:dx\.)?doi\.org/(10\.\d{4,9}/[^\s?#]+)",
    re.IGNORECASE,
)


def normalize_doi(raw: str) -> str:
    doi = raw.strip().removeprefix("doi:").removeprefix("DOI:").strip()
    doi = doi.rstrip(".,;)")
    return doi


def extract_doi_candidates(text: str) -> list[str]:
    """Return unique DOI candidates inferred from a query string or URL."""
    text = text.strip()
    if not text:
        return []

    found: list[str] = []
    seen: set[str] = set()

    def add(candidate: str) -> None:
        doi = normalize_doi(candidate)
        if not doi or doi in seen:
            return
        seen.add(doi)
        found.append(doi)

    if match := DOI_ORG_RE.search(text):
        add(match.group(1))

    if match := SCIENCE_ARTICLE_RE.search(text):
        add(match.group(1))

    if match := SPRINGER_ARTICLE_RE.search(text):
        add(f"10.{match.group(1).replace('%2F', '/')}")

    if match := NATURE_ARTICLE_RE.search(text):
        add(f"10.1038/{match.group(1)}")

    if text.lower().startswith("doi:"):
        add(text.split(":", 1)[1])

    for match in DOI_BODY_RE.finditer(text):
        add(match.group(1))

    return found


def looks_like_doi_or_publisher_url(text: str) -> bool:
    lowered = text.strip().lower()
    if not lowered:
        return False
    if lowered.startswith(("http://", "https://", "doi:")):
        return True
    if DOI_BODY_RE.search(text):
        return True
    return bool(NATURE_ARTICLE_RE.search(text) or SCIENCE_ARTICLE_RE.search(text))
