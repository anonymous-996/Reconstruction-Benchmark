"""Normalize and parse raw bibliography strings extracted from PDFs."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ai_professor.search.doi import extract_doi_candidates

_ARXIV_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?arxiv\.org/(?:abs|pdf)/([^\s?#]+?)(?:\.pdf)?",
    re.IGNORECASE,
)
_ARXIV_NEW_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5}(?:v\d+)?)\b", re.IGNORECASE)
_ARXIV_OLD_ID_RE = re.compile(r"\b([a-z\-]+/\d{7})\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})[a-z]?\b")
_FIRST_AUTHOR_RE = re.compile(r"^([A-Z][A-Za-z\-']+)")
_AUTHOR_CITATION_START_RE = re.compile(
    r"^(?:\[?\d+\]?\s+)?"
    r"(?:[A-Z][A-Za-z\-']+(?:\s+et\s+al\.?)?,\s+[A-Z]"
    r"|[A-Z][A-Za-z\-']+\s+and\s+[A-Z])"
)
_NUMBERED_BRACKET_REF_RE = re.compile(r"^\[\d+\]\s+")
_INITIALS_FIRST_AUTHOR_RE = re.compile(
    r"^(?:\[?\d+\]?\s+)?"
    r"(?:(?:[A-Z]\.\s+)+[A-Z][A-Za-z\-']+"
    r"|[A-Z]\.\s+[A-Z][A-Za-z\-']+\s+and\s+[A-Z])"
)
_ORG_AUTHOR_RE = re.compile(
    r"^(?:\[?\d+\]?\s+)?[A-Z][A-Za-z0-9\-]+(?:[\.\-][A-Z][A-Za-z0-9\-]+)*\.\s+"
)
_GLUED_INITIALS_AUTHOR_RE = re.compile(
    r"^(?:\[?\d+\]?\s+)?(?:[A-Z]\.)+[A-Z][A-Za-z\-']+"
)
_HAS_URL_RE = re.compile(r"https?://", re.IGNORECASE)
# Academic prose that appears after bibliography sections in PDF text extraction.
_BODY_TEXT_START_RE = re.compile(
    r"^(?:Prior work|In (?:this (?:paper|work)|contrast|addition)|"
    r"We (?:show|find|observe|also|note)|Our (?:results|work|analysis)|"
    r"To the best of our knowledge|This (?:paper|work)|These results|"
    r"For (?:larger|smaller)|However,|Moreover,|Interestingly,|"
    r"As shown|Note that|Figure \d|Table \d)",
    re.IGNORECASE,
)
_FIGURE_TABLE_RE = re.compile(r"\b(?:Figure|Fig\.|Table)\s+\d+", re.IGNORECASE)
# Chart axis labels often appear as "(number of datapoints)" etc.
_AXIS_LABEL_RE = re.compile(
    r"\(\s*(?:number|amount|fraction|share|size|score|rate|ratio|percent|error|loss|"
    r"accuracy|precision|recall|datapoints?|samples?|examples?|parameters?)\s+of\b",
    re.IGNORECASE,
)
# PDF column bleed: page number followed by a chart/table fragment, not a citation.
_COLUMN_BLEED_AFTER_URL_RE = re.compile(
    r"(https?://arxiv\.org/abs/\S+?)(?:\.\d+)?\s+"
    r"(?:\d{1,3}\s+[A-Z]|(?=[a-z]{2,}\b)(?!(?:pp|vol|no)\b))",
    re.IGNORECASE,
)
_NUMERIC_CLUSTER_RE = re.compile(
    r"(?:\d+\.?\d*\s*[×x]\s*\d{2,}){2,}",
    re.IGNORECASE,
)
_TRAILING_NOISE_RE = re.compile(
    r"(?:\s+\d{1,3}\s*$|\s+\d{1,3}\s+[A-Z]\s+\S+.*$)",
    re.IGNORECASE,
)
_SCIENTIFIC_NOTATION_RE = re.compile(
    r"\d+\.?\d*\s*[×x]\s*10|\d+\.?\d*\s*[×x]\s*\d{2,}",
    re.IGNORECASE,
)
_TICK_LABEL_LINE_RE = re.compile(r"^\d{2,3}(?:\s+\d{2,3}){2,}(?:\s|$)")
_CITATION_CONTINUATION_RE = re.compile(
    r"^(?:\(?\d+\)?[:\.]?\s*)?(?:pp\.?\s*)?\d+[\-–—]\d+"
    r"(?:\s*,\s*(?:19|20)\d{2}\.?)?\s*$"
    r"|\(?(?:19|20)\d{2}\)?[:\.]\s*\d+[\-–—]\d+",
    re.IGNORECASE,
)
_EXPONENT_CLUSTER_RE = re.compile(r"(?:\d+\.?\d*e[+\-]?\d+){2,}", re.IGNORECASE)
# Leading line/page number before chart debris (not "[1] Author" or "1. Author").
_CHART_ROW_PREFIX_RE = re.compile(
    r"^\d{1,3}\s+(?![\[(])(?![A-Z][A-Za-z\-']+,\s+[A-Z])",
)
# PDF extraction sometimes glues words: "Trainandtestlosses".
_GLUED_LOWERCASE_WORD_RE = re.compile(r"(?<![:/.\-])[a-z]{18,}(?![a-z]*\.(?:org|edu|com|net))")


@dataclass(frozen=True)
class ParsedCitation:
    raw: str
    title: str | None
    first_author_family: str | None
    year: int | None


def _letter_digit_ratio(stripped: str) -> tuple[int, int]:
    letters = sum(char.isalpha() for char in stripped)
    digits = sum(char.isdigit() for char in stripped)
    return letters, digits


def _has_publication_year(text: str) -> bool:
    return _YEAR_RE.search(text) is not None


def looks_like_bibliography_entry(text: str) -> bool:
    stripped = trim_citation_garbage(text).strip()
    if len(stripped) < 20:
        return False
    if _BODY_TEXT_START_RE.match(stripped):
        return False
    if extract_arxiv_id_from_text(stripped):
        return True
    if extract_doi_candidates(stripped):
        return True
    if _AUTHOR_CITATION_START_RE.match(stripped):
        return True
    if _NUMBERED_BRACKET_REF_RE.match(stripped):
        return True
    if re.match(r"^\d+\.\s+[A-Z]", stripped):
        return True
    if _INITIALS_FIRST_AUTHOR_RE.match(stripped):
        return True
    if _GLUED_INITIALS_AUTHOR_RE.match(stripped):
        return True
    if _ORG_AUTHOR_RE.match(stripped):
        return True
    if _HAS_URL_RE.search(stripped) and _has_publication_year(stripped):
        return True
    if re.match(r"^@\w+\s*\{", stripped, re.IGNORECASE):
        return True
    return False


def is_references_section_end_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _CITATION_CONTINUATION_RE.match(stripped):
        return False
    if _BODY_TEXT_START_RE.match(stripped):
        return True
    if _NUMERIC_CLUSTER_RE.search(stripped):
        return True
    if _TICK_LABEL_LINE_RE.match(stripped):
        return True
    if re.match(r"^(?:Figure|Fig\.|Table)\s+\d+", stripped, re.IGNORECASE):
        return True
    if re.match(r"^A\.\d+(?:\.\d+)*\s+\S", stripped):
        return True
    letters, digits = _letter_digit_ratio(stripped)
    if len(stripped) > 50 and digits >= 6 and letters < 8:
        return True
    return False


def trim_citation_garbage(text: str) -> str:
    cleaned = " ".join(text.split())
    match = _COLUMN_BLEED_AFTER_URL_RE.search(cleaned)
    if match:
        cleaned = cleaned[: match.start()] + match.group(1)
    cleaned = re.sub(
        r"\b(?:Figure|Fig\.|Table)\s+\d+.*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(r"\bPrior work\b.*$", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned.rstrip(".,; ")


def is_reference_section_debris_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _CITATION_CONTINUATION_RE.match(stripped):
        return False
    if looks_like_bibliography_entry(stripped):
        return False
    if _TICK_LABEL_LINE_RE.match(stripped):
        return True
    if _BODY_TEXT_START_RE.match(stripped):
        return True
    if _CHART_ROW_PREFIX_RE.match(stripped):
        return True
    if _AXIS_LABEL_RE.search(stripped):
        return True
    if _FIGURE_TABLE_RE.search(stripped):
        return True
    if _GLUED_LOWERCASE_WORD_RE.search(stripped):
        return True
    if _SCIENTIFIC_NOTATION_RE.search(stripped):
        return True
    if _EXPONENT_CLUSTER_RE.search(stripped):
        return True
    if _NUMERIC_CLUSTER_RE.search(stripped):
        return True
    letters, digits = _letter_digit_ratio(stripped)
    if digits >= 8 and letters < 12:
        return True
    if digits > letters and digits >= 6 and not _has_publication_year(stripped):
        return True
    return False


def is_reference_noise(text: str) -> bool:
    stripped = trim_citation_garbage(text).strip()
    if len(stripped) < 20:
        return True
    if is_reference_section_debris_line(stripped):
        return True
    if _BODY_TEXT_START_RE.match(stripped):
        return True
    if _NUMERIC_CLUSTER_RE.search(stripped) and not looks_like_bibliography_entry(stripped):
        return True
    if _SCIENTIFIC_NOTATION_RE.search(stripped) and not looks_like_bibliography_entry(stripped):
        return True
    letters, digits = _letter_digit_ratio(stripped)
    if digits > letters and digits >= 8 and not _has_publication_year(stripped):
        return True
    if not looks_like_bibliography_entry(stripped):
        return True
    return False


def looks_truncated_reference(text: str) -> bool:
    if is_reference_noise(text):
        return False
    stripped = text.rstrip()
    if re.search(r",\s*and\s*$", stripped, re.IGNORECASE):
        return True
    if "URLhttps://" in stripped.replace(" ", "") and "arxiv.org/abs/" not in stripped.replace(" ", ""):
        return True
    if len(stripped) < 90 and not stripped.endswith((".", ")")):
        return True
    return False


def normalize_reference_query(raw: str) -> str:
    text = trim_citation_garbage(raw)
    text = " ".join(text.split())
    text = _TRAILING_NOISE_RE.sub("", text).strip()
    text = re.sub(r"\bURL\s*(?=https?://)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"URL(?=https?://)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"https?\s*:\s*//", "https://", text, flags=re.IGNORECASE)
    text = re.sub(r"(https://arxiv\.org/abs/[^\s]+)\s+([0-9][^\s]*)", r"\1\2", text)
    text = re.sub(r"(arxiv\.org/abs/[^\s,]+)\s+([0-9][^\s,]*)", r"\1\2", text, flags=re.IGNORECASE)
    text = re.sub(r"\bIn([A-Z])", r"In \1", text)
    text = re.sub(r"\.([A-Z])", r". \1", text)
    return text.strip()


def extract_arxiv_id_from_text(text: str) -> str | None:
    normalized = normalize_reference_query(text).replace(" ", "")
    match = _ARXIV_URL_RE.search(normalized)
    if match:
        candidate = match.group(1).replace(" ", "")
        if _ARXIV_NEW_ID_RE.fullmatch(candidate) or _ARXIV_OLD_ID_RE.fullmatch(candidate):
            return candidate
    for pattern in (_ARXIV_NEW_ID_RE, _ARXIV_OLD_ID_RE):
        matches = pattern.findall(normalized)
        if matches:
            return matches[-1]
    return None


def extract_title_from_citation(raw: str) -> str | None:
    text = normalize_reference_query(raw)
    text = re.sub(r"URL\s*https?://\S+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"https?://\S+", "", text).strip()
    year_match = None
    for match in _YEAR_RE.finditer(text):
        year_match = match
    if year_match is None:
        return None
    before_year = text[: year_match.start()].strip().rstrip(",.;")
    parts = [part.strip() for part in re.split(r"\.\s+", before_year) if part.strip()]
    if len(parts) < 2:
        return None
    candidates = [part for part in parts[1:] if len(part) >= 15]
    if not candidates:
        candidates = parts[1:]
    title = max(candidates, key=len)
    title = re.sub(r"^(In|Proceedings of|Conference on)\s+", "", title, flags=re.IGNORECASE)
    return title if len(title) >= 12 else None


def parse_citation_fields(raw: str) -> ParsedCitation:
    normalized = normalize_reference_query(raw)
    author_match = _FIRST_AUTHOR_RE.match(normalized)
    year_match = None
    for match in _YEAR_RE.finditer(normalized):
        year_match = match
    return ParsedCitation(
        raw=normalized,
        title=extract_title_from_citation(normalized),
        first_author_family=author_match.group(1) if author_match else None,
        year=int(year_match.group(1)) if year_match else None,
    )
