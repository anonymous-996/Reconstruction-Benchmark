"""Unified seed paper resolution for uploads, preprints, and journal papers."""

from __future__ import annotations

from ai_professor.config import Settings, get_settings
from ai_professor.models.schemas import PaperRecord

MULTI_PREFIX = "multi:"
_SEED_BLOCK_SEPARATOR = "\n\n---\n\n"
from ai_professor.search.arxiv_client import looks_like_arxiv_query, resolve_arxiv_seed_paper
from ai_professor.search.crossref_client import fetch_crossref_doi, search_crossref_by_title
from ai_professor.search.doi import extract_doi_candidates, looks_like_doi_or_publisher_url
from ai_professor.search.local_paper import is_local_paper_ref, resolve_local_paper
from ai_professor.search.keywords import title_similarity_score
from ai_professor.search.openalex_client import search_openalex_by_title
from ai_professor.search.openreview_client import search_openreview_by_title
from ai_professor.search.publisher_metadata import enrich_publisher_abstract
from ai_professor.search.semantic_scholar_client import SemanticScholarClient


def _finalize_record(record: PaperRecord) -> PaperRecord:
    return enrich_publisher_abstract(record)


def _resolve_via_crossref(query: str) -> PaperRecord | None:
    for doi in extract_doi_candidates(query):
        record = fetch_crossref_doi(doi)
        if record is not None:
            return _finalize_record(record)
    record = search_crossref_by_title(query)
    if record is not None:
        return _finalize_record(record)
    return None


def _resolve_via_semantic_scholar(query: str, settings: Settings | None = None) -> PaperRecord | None:
    settings = settings or get_settings()
    if not settings.semantic_scholar_enabled:
        return None
    client = SemanticScholarClient(settings)
    try:
        record = client.resolve_seed_query(query)
        if record is not None:
            return _finalize_record(record)
        return None
    finally:
        client.close()


def _resolve_via_openreview(query: str, settings: Settings | None = None) -> PaperRecord | None:
    settings = settings or get_settings()
    if not settings.openreview_enabled:
        return None
    record = search_openreview_by_title(query, settings=settings)
    if record is None:
        return None
    # Prefer a Semantic Scholar / arXiv twin when titles drifted slightly but
    # authors match (common for OpenReview ↔ arXiv revisions).
    enriched = _enrich_openreview_via_semantic_scholar(record, settings)
    return _finalize_record(enriched or record)


def _author_overlap_score(left: list[str], right: list[str]) -> float:
    if not left or not right:
        return 0.0

    def _norm(name: str) -> str:
        parts = [part for part in name.lower().replace("-", " ").split() if part]
        return parts[-1] if parts else ""

    left_keys = {_norm(name) for name in left if _norm(name)}
    right_keys = {_norm(name) for name in right if _norm(name)}
    if not left_keys or not right_keys:
        return 0.0
    return len(left_keys & right_keys) / max(len(left_keys), len(right_keys))


def _enrich_openreview_via_semantic_scholar(
    openreview_record: PaperRecord,
    settings: Settings,
) -> PaperRecord | None:
    if not settings.semantic_scholar_enabled:
        return None
    client = SemanticScholarClient(settings)
    try:
        # Exact / near-exact title first.
        exact = client.resolve_seed_query(openreview_record.title)
        if exact is not None:
            return exact

        # Short query (acronym / leading phrase) + author overlap for renames.
        head = openreview_record.title.split(":", 1)[0].strip()
        if len(head) < 4:
            return None
        matches = client.search([head], limit=10)
        best: PaperRecord | None = None
        best_score = 0.0
        for candidate in matches:
            author_score = _author_overlap_score(
                openreview_record.authors,
                candidate.authors,
            )
            if author_score < 0.5:
                continue
            title_score = title_similarity_score(
                openreview_record.title,
                candidate.title,
            )
            combined = 0.55 * author_score + 0.45 * max(title_score, 0.35)
            if combined > best_score:
                best_score = combined
                best = candidate
        if best is not None and best_score >= 0.45:
            return best
        return None
    finally:
        client.close()


def normalize_seed_queries(seed_paper_arg: str | list[str]) -> list[str]:
    if isinstance(seed_paper_arg, list):
        return [query.strip() for query in seed_paper_arg if query and query.strip()]
    text = seed_paper_arg.strip()
    if not text:
        raise ValueError("Seed paper query is required")
    if "\n" in text:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) > 1:
            return lines
    return [text]


def seed_query_label(queries: list[str]) -> str:
    return "\n".join(queries)


def combine_seed_papers(queries: list[str], settings: Settings | None = None) -> PaperRecord:
    cleaned = normalize_seed_queries(queries)
    if not cleaned:
        raise ValueError("At least one seed paper is required")
    if len(cleaned) == 1:
        return resolve_seed_paper(cleaned[0], settings)

    settings = settings or get_settings()
    papers = [resolve_seed_paper(query, settings) for query in cleaned]
    blocks = [
        f"[{paper.paper_id}] {paper.title}\nAbstract: {paper.abstract}"
        for paper in papers
    ]
    return PaperRecord(
        paper_id=f"{MULTI_PREFIX}{'+'.join(paper.paper_id for paper in papers)}",
        title=f"{len(papers)} seed papers",
        abstract=_SEED_BLOCK_SEPARATOR.join(blocks),
        authors=[],
        published=None,
        url=None,
        source="multi",
    )


def resolve_seed_context(
    seed_paper_arg: str | list[str],
    settings: Settings | None = None,
) -> tuple[PaperRecord, list[str], str]:
    queries = normalize_seed_queries(seed_paper_arg)
    paper = combine_seed_papers(queries, settings)
    return paper, queries, seed_query_label(queries)


def _is_plain_title_query(text: str) -> bool:
    return not looks_like_doi_or_publisher_url(text) and not looks_like_arxiv_query(text)


def resolve_seed_paper(query: str, settings: Settings | None = None) -> PaperRecord:
    text = query.strip()
    if not text:
        raise ValueError("Seed paper query is required")
    if is_local_paper_ref(text):
        return resolve_local_paper(text, settings)

    settings = settings or get_settings()

    if looks_like_doi_or_publisher_url(text):
        record = _resolve_via_semantic_scholar(text, settings)
        if record is not None:
            return record
        record = _resolve_via_crossref(text)
        if record is not None:
            return record
        if settings.openalex_enabled:
            record = search_openalex_by_title(text, settings=settings)
            if record is not None:
                return record

    if _is_plain_title_query(text) and settings.semantic_scholar_enabled:
        record = _resolve_via_semantic_scholar(text, settings)
        if record is not None:
            return record
        record = _resolve_via_openreview(text, settings)
        if record is not None:
            return record

    if looks_like_arxiv_query(text):
        return resolve_arxiv_seed_paper(text)

    try:
        return resolve_arxiv_seed_paper(text)
    except ValueError:
        record = _resolve_via_semantic_scholar(text, settings)
        if record is not None:
            return record
        record = _resolve_via_crossref(text)
        if record is not None:
            return record
        if settings.openalex_enabled:
            record = search_openalex_by_title(text, settings=settings)
            if record is not None:
                return record
        record = _resolve_via_openreview(text, settings)
        if record is not None:
            return record
        raise ValueError(
            f"No matching paper found for '{query}'. "
            "Upload the PDF or text file, or provide an exact title, DOI, or paper URL."
        ) from None
