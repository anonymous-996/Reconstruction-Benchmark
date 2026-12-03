"""Fetch missing abstracts from publisher pages when metadata APIs omit them."""

from __future__ import annotations

import html
import re
from urllib.parse import urlparse

import httpx

from ai_professor.models.schemas import PaperRecord
from ai_professor.search.doi import extract_doi_candidates

_NATURE_ABS_RE = re.compile(
    r'id="Abs1-content"[^>]*>(.*?)</div>',
    re.IGNORECASE | re.DOTALL,
)
_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(fragment: str) -> str:
    text = _TAG_RE.sub(" ", fragment)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _nature_article_url_from_doi(doi: str) -> str | None:
    normalized = doi.removeprefix("doi:").strip()
    if normalized.startswith("10.1038/"):
        slug = normalized.split("/", 1)[1]
        return f"https://www.nature.com/articles/{slug}"
    return None


def _candidate_publisher_urls(record: PaperRecord) -> list[str]:
    urls: list[str] = []
    if record.url and record.url.startswith("http"):
        urls.append(record.url)
    for doi in extract_doi_candidates(record.paper_id):
        nature_url = _nature_article_url_from_doi(doi)
        if nature_url:
            urls.append(nature_url)
    if record.url:
        for doi in extract_doi_candidates(record.url):
            nature_url = _nature_article_url_from_doi(doi)
            if nature_url:
                urls.append(nature_url)
    deduped: list[str] = []
    seen: set[str] = set()
    for url in urls:
        if url not in seen:
            seen.add(url)
            deduped.append(url)
    return deduped


def _fetch_nature_abstract(url: str) -> str:
    try:
        response = httpx.get(
            url,
            headers={"User-Agent": "AI-Professor/0.1.0"},
            timeout=30.0,
            follow_redirects=True,
        )
        response.raise_for_status()
    except httpx.HTTPError:
        return ""
    match = _NATURE_ABS_RE.search(response.text)
    if not match:
        return ""
    return _strip_html(match.group(1))


def enrich_publisher_abstract(record: PaperRecord) -> PaperRecord:
    if record.abstract.strip():
        return record
    for url in _candidate_publisher_urls(record):
        host = urlparse(url).netloc.lower()
        abstract = ""
        if "nature.com" in host:
            abstract = _fetch_nature_abstract(url)
        if len(abstract) >= 80:
            return record.model_copy(update={"abstract": abstract, "url": record.url or url})
    return record
