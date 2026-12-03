"""Extract bibliography entries from paper text and PDFs."""

from __future__ import annotations

import io
import re

from pypdf import PdfReader

from ai_professor.search.local_paper import resolve_local_paper_file
from ai_professor.search.reference_normalization import (
    is_reference_noise,
    is_reference_section_debris_line,
    is_references_section_end_line,
    looks_truncated_reference,
    normalize_reference_query,
    trim_citation_garbage,
)

REFERENCES_HEADING_RE = re.compile(
    r"(?im)^(?:references|bibliography|works\s+cited|literature\s+cited)"
    r"(?:\s+(?:and|&)\s+notes?)?\s*$"
)
INLINE_REFERENCES_HEADING_RE = re.compile(
    r"(?i)\breferences(?:\s+(?:and|&)\s+notes?)?\b\s*"
)
NUMBERED_REF_START_RE = re.compile(
    r"^\s*(?:"
    r"\[\d+\]"
    r"|\d+\.\s+"
    r"|\d+\s+"
    r"|\(\d+\)\s+"
    r")",
)
_LEADING_REFERENCE_MARKER_RE = re.compile(
    r"^(?:\[\d+\]|\(\d+\)|\d+\.)\s+",
)
BIBTEX_ENTRY_RE = re.compile(r"@\w+\s*\{", re.IGNORECASE)
BRACKET_REF_MARKER_RE = re.compile(r"\[\d+\]")
MIN_BRACKET_NUMBERED_REFERENCES = 5
MIN_EXTRACTED_REFERENCES = 3


def _extract_bracket_numbered_references(tail: str) -> list[str] | None:
    """Split bibliography tails dominated by ``[N]`` markers (common in arXiv PDFs)."""
    scan_window = tail[:80_000]
    unique_markers = set(BRACKET_REF_MARKER_RE.findall(scan_window))
    if len(unique_markers) < MIN_BRACKET_NUMBERED_REFERENCES:
        return None

    parts = re.split(r"(?=^\[\d+\]\s)", tail, flags=re.MULTILINE)
    entries: list[str] = []
    for part in parts:
        part = part.strip()
        if not part.startswith("["):
            continue

        collapsed: list[str] = []
        for line in part.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if is_references_section_end_line(stripped):
                break
            if is_reference_section_debris_line(stripped):
                continue
            collapsed.append(stripped)

        text = " ".join(collapsed).strip()
        if len(text) >= 12:
            entries.append(text)

    if len(entries) >= MIN_BRACKET_NUMBERED_REFERENCES:
        return entries
    return None


def _split_merged_numbered_references(entries: list[str]) -> list[str]:
    split_re = re.compile(r"(?=\[\d+\]\s)")
    split: list[str] = []
    for entry in entries:
        if len(BRACKET_REF_MARKER_RE.findall(entry)) > 1:
            split.extend(part.strip() for part in split_re.split(entry) if part.strip())
        else:
            split.append(entry)
    return split


def split_pasted_references(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []

    if BIBTEX_ENTRY_RE.search(cleaned):
        return _split_bibtex_entries(cleaned)

    lines = [line.rstrip() for line in cleaned.splitlines()]
    entries: list[str] = []
    current: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current:
                entries.append(" ".join(current).strip())
                current = []
            continue
        if NUMBERED_REF_START_RE.match(stripped) and current:
            entries.append(" ".join(current).strip())
            current = [NUMBERED_REF_START_RE.sub("", stripped).strip()]
            continue
        current.append(stripped)

    if current:
        entries.append(" ".join(current).strip())

    if len(entries) <= 1 and "\n" in cleaned:
        entries = [item.strip() for item in cleaned.splitlines() if item.strip()]

    return [entry for entry in entries if len(entry) >= 12]


def _split_bibtex_entries(text: str) -> list[str]:
    entries: list[str] = []
    starts = [match.start() for match in BIBTEX_ENTRY_RE.finditer(text)]
    if not starts:
        return []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        entry = text[start:end].strip()
        if entry:
            entries.append(entry)
    return entries


def _locate_references_tail(full_text: str) -> str | None:
    """Find bibliography tail text, including Nature-style inline headings."""
    match = REFERENCES_HEADING_RE.search(full_text)
    if match is not None:
        return full_text[match.end() :].strip()

    inline = INLINE_REFERENCES_HEADING_RE.search(full_text)
    if inline is not None:
        return full_text[inline.end() :].strip()

    tail_start = max(0, (len(full_text) * 3) // 5)
    search_region = full_text[tail_start:]
    inline = INLINE_REFERENCES_HEADING_RE.search(search_region)
    if inline is not None:
        return search_region[inline.end() :].strip()

    match = REFERENCES_HEADING_RE.search(search_region)
    if match is not None:
        return search_region[match.end() :].strip()
    return None


def extract_references_section_from_text(full_text: str) -> list[str]:
    normalized = full_text.replace("\r\n", "\n").replace("\r", "\n")
    tail = _locate_references_tail(normalized)
    if not tail:
        return []

    appendix_match = re.search(
        r"(?im)^(?:appendix|supplementary|acknowledg(?:e)?ments?)\s*$",
        tail,
    )
    if appendix_match:
        tail = tail[: appendix_match.start()].strip()

    bracket_entries = _extract_bracket_numbered_references(tail)
    if bracket_entries is not None:
        return _postprocess_reference_entries(bracket_entries)

    lines = tail.splitlines()
    entries: list[str] = []
    current: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current:
                entries.append(" ".join(current).strip())
                current = []
            continue
        if is_references_section_end_line(stripped):
            if current:
                entries.append(" ".join(current).strip())
                current = []
            break
        if is_reference_section_debris_line(stripped):
            if current:
                entries.append(" ".join(current).strip())
                current = []
            continue
        if _looks_like_new_reference_line(stripped) and current:
            entries.append(" ".join(current).strip())
            current = [NUMBERED_REF_START_RE.sub("", stripped).strip()]
            continue
        current.append(stripped)

    if current:
        entries.append(" ".join(current).strip())

    return _postprocess_reference_entries(
        [entry for entry in entries if len(entry) >= 12]
    )


def _strip_leading_reference_marker(text: str) -> str:
    return _LEADING_REFERENCE_MARKER_RE.sub("", text.strip(), count=1).strip()


def _postprocess_reference_entries(entries: list[str]) -> list[str]:
    split = _split_merged_numbered_references(entries)
    merged = _merge_truncated_entries(split)
    cleaned = [
        normalize_reference_query(trim_citation_garbage(_strip_leading_reference_marker(entry)))
        for entry in merged
    ]
    return [entry for entry in cleaned if entry and not is_reference_noise(entry)]


def _merge_truncated_entries(entries: list[str]) -> list[str]:
    if not entries:
        return []
    merged: list[str] = []
    index = 0
    while index < len(entries):
        current = entries[index]
        while index + 1 < len(entries) and looks_truncated_reference(current):
            nxt = entries[index + 1]
            if NUMBERED_REF_START_RE.match(nxt) or BRACKET_REF_MARKER_RE.match(nxt):
                break
            index += 1
            current = f"{current} {nxt}".strip()
        merged.append(current)
        index += 1
    return merged


def _looks_like_new_reference_line(line: str) -> bool:
    if is_reference_section_debris_line(line):
        return False
    if NUMBERED_REF_START_RE.match(line):
        return True
    if re.match(r"^\[\d+\]", line):
        return True
    if re.match(r"^(?:\[?\d+\]?\s+)?(?:[A-Z]\.\s+)+[A-Z]", line) and len(line) > 30:
        return True
    if re.match(r"^[A-Z][A-Za-z\-']+,\s+[A-Z]", line) and len(line) > 30:
        return True
    return False


def _extract_pdf_text(reader: PdfReader, *, page_indices: list[int] | None = None) -> str:
    pages = reader.pages
    indices = page_indices if page_indices is not None else range(len(pages))
    chunks: list[str] = []
    for index in indices:
        if 0 <= index < len(pages):
            chunks.append(pages[index].extract_text() or "")
    return "\n".join(chunks).strip()


def extract_references_from_pdf_bytes(data: bytes) -> list[str]:
    reader = PdfReader(io.BytesIO(data))
    full_text = _extract_pdf_text(reader)
    if not full_text:
        return []

    refs = extract_references_section_from_text(full_text)
    if len(refs) >= MIN_EXTRACTED_REFERENCES:
        return refs

    page_count = len(reader.pages)
    if page_count > 4:
        tail_pages = list(range(max(0, page_count - 8), page_count))
        tail_text = _extract_pdf_text(reader, page_indices=tail_pages)
        if tail_text and tail_text != full_text:
            tail_refs = extract_references_section_from_text(tail_text)
            if len(tail_refs) > len(refs):
                return tail_refs
    return refs


def extract_references_from_local_paper(paper_ref: str) -> list[str]:
    from ai_professor.search.local_paper import is_local_paper_ref, local_paper_id

    if not is_local_paper_ref(paper_ref):
        return []
    upload_id = local_paper_id(paper_ref)
    file_path, _filename = resolve_local_paper_file(upload_id)
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return extract_references_from_pdf_bytes(file_path.read_bytes())
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    refs = extract_references_section_from_text(text)
    if refs:
        return refs
    return split_pasted_references(text)
