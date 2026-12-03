"""Parse Nature X posts into paper candidates."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

NATURE_PAPER_PREFIX = "Nature research paper:"
_NATURE_ARTICLE_RE = re.compile(
    r"https?://(?:www\.)?nature\.com/articles/[A-Za-z0-9._\-]+",
    re.I,
)
_DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.I)


@dataclass
class ParsedNaturePost:
    post_id: str
    text: str
    created_at: str | None
    post_url: str
    paper_title: str | None
    paper_url: str | None
    paper_doi: str | None


def _expanded_urls(post: dict[str, Any]) -> list[str]:
    entities = post.get("entities") or {}
    urls = entities.get("urls") or []
    out: list[str] = []
    for item in urls:
        for key in ("expanded_url", "unwound_url", "url"):
            value = item.get(key)
            if value:
                out.append(str(value))
                break
    return out


def extract_nature_article_url(text: str, urls: list[str] | None = None) -> str | None:
    for candidate in list(urls or []) + _NATURE_ARTICLE_RE.findall(text or ""):
        match = _NATURE_ARTICLE_RE.search(candidate)
        if match:
            return match.group(0).rstrip(").,;")
    return None


def nature_url_to_doi(url: str | None) -> str | None:
    if not url:
        return None
    path = urlparse(url).path.rstrip("/")
    slug = path.split("/")[-1]
    if not slug:
        return None
    # Nature article DOIs are typically 10.1038/<slug>
    if slug.startswith("s") or slug[0].isdigit():
        return f"doi:10.1038/{slug}"
    return None


def extract_paper_title(text: str) -> str | None:
    raw = (text or "").strip()
    if not raw.lower().startswith(NATURE_PAPER_PREFIX.lower()):
        return None
    title = raw[len(NATURE_PAPER_PREFIX) :].strip()
    # Drop trailing URL if present on same line.
    title = _NATURE_ARTICLE_RE.sub("", title).strip(" -\n\t")
    return title or None


def is_nature_research_paper_post(text: str) -> bool:
    return (text or "").lstrip().lower().startswith(NATURE_PAPER_PREFIX.lower())


def parse_nature_post(post: dict[str, Any], *, username: str = "Nature") -> ParsedNaturePost | None:
    post_id = str(post.get("id") or "").strip()
    text = str(post.get("text") or "")
    if not post_id or not is_nature_research_paper_post(text):
        return None
    urls = _expanded_urls(post)
    paper_url = extract_nature_article_url(text, urls)
    doi = None
    if paper_url:
        doi = nature_url_to_doi(paper_url)
    if not doi:
        doi_match = _DOI_RE.search(text)
        if doi_match:
            doi = f"doi:{doi_match.group(0)}"
    return ParsedNaturePost(
        post_id=post_id,
        text=text,
        created_at=post.get("created_at"),
        post_url=f"https://x.com/{username}/status/{post_id}",
        paper_title=extract_paper_title(text),
        paper_url=paper_url,
        paper_doi=doi,
    )
