"""Canonical paper identity for deduplicating search hits and evidence citations."""

from __future__ import annotations

import re

from ai_professor.models.schemas import PaperRecord
from ai_professor.search.doi import normalize_doi

_ARXIV_CORE = re.compile(r"(\d{4}\.\d{4,5})")
_ARXIV_ID = re.compile(r"^arxiv:(\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)
_ARXIV_BARE = re.compile(r"^(\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)
_ARXIV_IN_DOI = re.compile(r"10\.48550/ar[xX]iv\.(\d{4}\.\d{4,5})", re.IGNORECASE)
_ARXIV_ANYWHERE = re.compile(r"arxiv[:\s/]+(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)


def _arxiv_key(arxiv_core: str) -> str:
    return f"arxiv:{arxiv_core.lower()}"


def canonical_paper_key(paper_id: str) -> str:
    """Map aliases (versions, DOI mirrors) to one deduplication key."""
    text = (paper_id or "").strip()
    if not text:
        return ""

    lowered = text.lower()
    if lowered.startswith("local:"):
        return lowered

    if match := _ARXIV_ID.match(text):
        return _arxiv_key(match.group(1))

    if match := _ARXIV_BARE.match(text):
        return _arxiv_key(match.group(1))

    if lowered.startswith("doi:"):
        doi = normalize_doi(text.split(":", 1)[1])
        if match := _ARXIV_IN_DOI.match(doi):
            return _arxiv_key(match.group(1))
        return f"doi:{doi.lower()}"

    if match := _ARXIV_ANYWHERE.search(text):
        return _arxiv_key(match.group(1))

    if match := _ARXIV_CORE.search(text):
        return _arxiv_key(match.group(1))

    return lowered


def preferred_paper_id(*paper_ids: str) -> str:
    """Pick the cleanest display id among aliases for the same paper."""
    candidates = [paper_id.strip() for paper_id in paper_ids if paper_id and paper_id.strip()]
    if not candidates:
        return ""

    for paper_id in candidates:
        if _ARXIV_ID.match(paper_id) and "v" not in paper_id.split(":")[-1]:
            return f"arxiv:{_ARXIV_ID.match(paper_id).group(1).lower()}"

    for paper_id in candidates:
        if match := _ARXIV_ID.match(paper_id):
            return f"arxiv:{match.group(1).lower()}"

    for paper_id in candidates:
        if paper_id.lower().startswith("arxiv:"):
            return paper_id

    for paper_id in candidates:
        if paper_id.lower().startswith("doi:"):
            return paper_id

    return candidates[0]


def dedupe_paper_ids(paper_ids: list[str]) -> list[str]:
    """Return unique paper ids preserving first-seen order."""
    grouped: dict[str, list[str]] = {}
    order: list[str] = []
    for paper_id in paper_ids:
        key = canonical_paper_key(paper_id)
        if not key:
            continue
        if key not in grouped:
            order.append(key)
            grouped[key] = []
        grouped[key].append(paper_id)
    return [preferred_paper_id(*grouped[key]) for key in order]


def seed_ref_identity_key(ref: str) -> str:
    """Canonical identity for a seed reference string (title, DOI, arXiv ID, etc.)."""
    text = (ref or "").strip()
    if not text:
        return ""
    return canonical_paper_key(text)


def seed_identity_keys_from_result(result: object) -> set[str]:
    """Collect canonical identity keys from a completed benchmark result."""
    keys: set[str] = set()
    for attr in ("seed_paper_id", "seed_paper_title", "seed_query"):
        value = getattr(result, attr, None)
        if not value:
            continue
        key = seed_ref_identity_key(str(value))
        if key:
            keys.add(key)
    return keys


def collect_known_seed_identity_keys(
    seed_refs: list[str],
    *,
    completed_results: list[object] | None = None,
) -> set[str]:
    keys: set[str] = set()
    for ref in seed_refs:
        key = seed_ref_identity_key(ref)
        if key:
            keys.add(key)
    for result in completed_results or []:
        keys.update(seed_identity_keys_from_result(result))
    return keys


def dedupe_seed_refs(
    refs: list[str],
    *,
    existing_refs: list[str] | None = None,
    completed_results: list[object] | None = None,
) -> tuple[list[str], list[str]]:
    """Return (all_refs, newly_added_refs) preserving first-seen order."""
    known_keys = collect_known_seed_identity_keys(
        list(existing_refs or []),
        completed_results=completed_results,
    )
    kept = [ref.strip() for ref in (existing_refs or []) if ref and ref.strip()]
    added: list[str] = []
    for ref in refs:
        cleaned = ref.strip()
        if not cleaned:
            continue
        key = seed_ref_identity_key(cleaned)
        if not key or key in known_keys:
            continue
        known_keys.add(key)
        kept.append(cleaned)
        added.append(cleaned)
    return kept, added


def dedupe_seed_ref_list(refs: list[str]) -> list[str]:
    """Deduplicate seed refs within a single list, preserving order."""
    deduped, _ = dedupe_seed_refs(refs)
    return deduped


def dedupe_paper_records(
    records: list[PaperRecord],
    *,
    top_k: int | None = None,
) -> list[PaperRecord]:
    """Keep the highest-scoring record per canonical paper identity."""
    best: dict[str, PaperRecord] = {}
    aliases: dict[str, list[str]] = {}
    for record in records:
        key = canonical_paper_key(record.paper_id)
        if not key:
            continue
        aliases.setdefault(key, []).append(record.paper_id)
        existing = best.get(key)
        if existing is None or record.relevance_score > existing.relevance_score:
            best[key] = record

    ranked = sorted(best.values(), key=lambda item: item.relevance_score, reverse=True)
    if top_k is not None:
        ranked = ranked[:top_k]

    normalized: list[PaperRecord] = []
    for record in ranked:
        key = canonical_paper_key(record.paper_id)
        preferred_id = preferred_paper_id(record.paper_id, *aliases.get(key, []))
        if preferred_id and preferred_id != record.paper_id:
            normalized.append(record.model_copy(update={"paper_id": preferred_id}))
        else:
            normalized.append(record)
    return normalized
