"""Resolve and build reference context for the v2 reference pipeline."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from ai_professor.config import Settings, get_settings
from ai_professor.models.schemas import PaperRecord, ReferenceContext, ReferenceEntry
from ai_professor.search.arxiv_client import (
    arxiv_id_from_paper,
    download_arxiv_pdf_bytes,
    publication_date_from_arxiv_text,
)
from ai_professor.search.crossref_client import fetch_crossref_reference_strings, search_crossref_by_title
from ai_professor.search.openalex_client import fetch_openalex_reference_strings
from ai_professor.search.openreview_client import (
    download_openreview_pdf_bytes,
    openreview_forum_id,
)
from ai_professor.search.dates import is_before_cutoff, parse_cutoff_date
from ai_professor.search.local_paper import is_local_paper_ref, local_paper_id, resolve_local_paper_file
from ai_professor.search.paper_identity import dedupe_paper_records
from ai_professor.search.reference_extraction import (
    extract_references_from_local_paper,
    extract_references_from_pdf_bytes,
    split_pasted_references,
)
from ai_professor.search.reference_normalization import (
    is_reference_noise,
    normalize_reference_query,
    trim_citation_garbage,
)
from ai_professor.search.reference_resolution import resolve_reference_query
from ai_professor.search.seed_paper import resolve_seed_paper
from ai_professor.search.semantic_scholar_client import SemanticScholarClient

MIN_REFERENCE_COUNT = 3
ANONYMOUS_PREFIX = "ref-"
_PUBLICATION_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def parse_reference_queries(text: str | list[str] | None) -> list[str]:
    if text is None:
        return []
    if isinstance(text, list):
        merged: list[str] = []
        for item in text:
            merged.extend(parse_reference_queries(item))
        return _dedupe_raw_strings(merged)
    return _dedupe_raw_strings(split_pasted_references(text))


def collect_reference_queries(
    *,
    seed_paper_ref: str,
    settings: Settings | None = None,
    target_paper: PaperRecord | None = None,
) -> list[str]:
    settings = settings or get_settings()
    ref = seed_paper_ref.strip()
    if not ref:
        raise ValueError("Seed paper is required for reference pipeline")

    if is_local_paper_ref(ref):
        extracted = extract_references_from_local_paper(ref)
        queries = _normalize_reference_queries(extracted)
        if len(queries) < MIN_REFERENCE_COUNT:
            from ai_professor.search.local_paper import local_paper_id, resolve_local_paper_file

            upload_id = local_paper_id(ref)
            file_path, _filename = resolve_local_paper_file(upload_id)
            if file_path.suffix.lower() == ".pdf":
                from pypdf import PdfReader

                reader = PdfReader(str(file_path), strict=False)
                pdf_text = "\n".join(
                    page.extract_text() or "" for page in reader.pages
                ).strip()
                if not pdf_text:
                    raise ValueError(
                        f"Could only extract {len(queries)} references from the seed paper PDF; "
                        f"need at least {MIN_REFERENCE_COUNT}. The PDF appears to have no "
                        "selectable text (scanned image or publisher copy protection). "
                        "Upload a text file with the References section pasted, or try again "
                        "with a different PDF export."
                    )
            raise ValueError(
                f"Could only extract {len(queries)} references from the seed paper PDF; "
                f"need at least {MIN_REFERENCE_COUNT}. Ensure the PDF has a References section."
            )
        return queries

    return _collect_remote_reference_queries(ref, settings, target_paper=target_paper)


def _normalize_reference_queries(raw_queries: list[str]) -> list[str]:
    queries = _dedupe_raw_strings(raw_queries)
    return [
        normalize_reference_query(trim_citation_garbage(query))
        for query in queries
        if not is_reference_noise(query)
    ]


def _collect_remote_reference_queries(
    seed_query: str,
    settings: Settings,
    *,
    target_paper: PaperRecord | None = None,
) -> list[str]:
    target = target_paper or resolve_seed_paper(seed_query, settings)
    collected: list[str] = []

    if settings.semantic_scholar_enabled:
        client = SemanticScholarClient(settings)
        try:
            collected.extend(client.fetch_reference_queries(target))
        finally:
            client.close()

    doi = _doi_for_paper(target, seed_query)
    if doi:
        collected.extend(fetch_crossref_reference_strings(doi))

    if settings.openalex_enabled:
        openalex_lookup = f"doi:{doi}" if doi else target.paper_id
        collected.extend(
            fetch_openalex_reference_strings(openalex_lookup, settings=settings)
        )

    collected.extend(_collect_arxiv_pdf_reference_queries(target, seed_query))
    collected.extend(_collect_openreview_pdf_reference_queries(target, seed_query, settings))

    queries = _normalize_reference_queries(_dedupe_raw_strings(collected))
    if len(queries) < MIN_REFERENCE_COUNT:
        openreview_hint = ""
        if target.source == "openreview" or openreview_forum_id(target, seed_query):
            openreview_hint = (
                " OpenReview metadata was found but PDF download may be blocked by "
                "a browser challenge — set OPENREVIEW_COOKIE or upload the PDF."
            )
        raise ValueError(
            f"Could only find {len(queries)} references for '{target.title}'; "
            f"need at least {MIN_REFERENCE_COUNT}. "
            "Tried Semantic Scholar, Crossref, OpenAlex, arXiv PDF, and OpenReview PDF "
            f"extraction; upload the PDF if automatic extraction also fails.{openreview_hint}"
        )
    return queries


def _collect_arxiv_pdf_reference_queries(
    target: PaperRecord,
    seed_query: str,
) -> list[str]:
    arxiv_id = arxiv_id_from_paper(target, seed_query)
    if not arxiv_id:
        return []
    pdf_bytes = download_arxiv_pdf_bytes(arxiv_id)
    if not pdf_bytes:
        return []
    return _normalize_reference_queries(extract_references_from_pdf_bytes(pdf_bytes))


def _collect_openreview_pdf_reference_queries(
    target: PaperRecord,
    seed_query: str,
    settings: Settings,
) -> list[str]:
    if not settings.openreview_enabled:
        return []
    forum_id = openreview_forum_id(target, seed_query)
    if not forum_id:
        # Title lookup for records that came from S2/arXiv but have OpenReview twins.
        from ai_professor.search.openreview_client import search_openreview_by_title

        twin = search_openreview_by_title(target.title, settings=settings)
        if twin is None:
            return []
        forum_id = openreview_forum_id(twin)
        if not forum_id:
            return []
    pdf_bytes = download_openreview_pdf_bytes(forum_id, settings=settings)
    if not pdf_bytes:
        return []
    return _normalize_reference_queries(extract_references_from_pdf_bytes(pdf_bytes))


def _doi_for_paper(paper: PaperRecord, seed_query: str) -> str | None:
    if paper.paper_id.startswith("doi:"):
        return paper.paper_id[4:]
    from ai_professor.search.doi import extract_doi_candidates

    for candidate in extract_doi_candidates(seed_query):
        return candidate
    for candidate in extract_doi_candidates(paper.url or ""):
        return candidate
    return None


def build_reference_context(
    *,
    seed_paper_ref: str,
    settings: Settings | None = None,
    literature_cutoff: date | str | None = None,
) -> ReferenceContext:
    settings = settings or get_settings()
    target_paper = resolve_seed_paper(seed_paper_ref.strip(), settings)
    reference_queries = collect_reference_queries(
        seed_paper_ref=seed_paper_ref,
        settings=settings,
        target_paper=target_paper,
    )

    target_paper_id = target_paper.paper_id
    step_a_cutoff = resolve_seed_step_a_cutoff(
        target_paper,
        seed_paper_ref=seed_paper_ref.strip(),
        settings=settings,
    )

    parsed_cutoff = (
        parse_cutoff_date(literature_cutoff) if literature_cutoff is not None else None
    )
    effective_step_a_cutoff = step_a_cutoff
    if parsed_cutoff is not None and parsed_cutoff < step_a_cutoff:
        effective_step_a_cutoff = parsed_cutoff

    def _resolve_one(index: int, raw: str) -> ReferenceEntry:
        anonymous_id = f"{ANONYMOUS_PREFIX}{index:03d}"
        entry = ReferenceEntry(raw=raw, anonymous_id=anonymous_id)
        try:
            resolved = resolve_reference_query(raw, settings)
            if target_paper_id and resolved.paper_id == target_paper_id:
                entry.resolution_error = "Skipped: matches held-out seed paper"
            elif parsed_cutoff is not None and not is_before_cutoff(
                resolved.published,
                parsed_cutoff,
            ):
                entry.resolution_error = "Skipped: published after HindSight literature cutoff"
            else:
                entry.resolved = resolved
        except ValueError as exc:
            entry.resolution_error = str(exc)
        return entry

    # References resolve independently; running them in a thread pool overlaps the
    # slow per-source lookups (arXiv sleeps, DBLP/OpenReview searches). The disk
    # cache is lock-guarded and results are reassembled in input order, so the
    # output is identical to sequential resolution.
    concurrency = max(1, getattr(settings, "reference_resolution_concurrency", 1))
    indexed = list(enumerate(reference_queries, start=1))
    if concurrency == 1 or len(indexed) <= 1:
        references: list[ReferenceEntry] = [
            _resolve_one(index, raw) for index, raw in indexed
        ]
    else:
        workers = min(concurrency, len(indexed))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            references = list(
                executor.map(lambda pair: _resolve_one(pair[0], pair[1]), indexed)
            )

    context = ReferenceContext(
        target_paper=target_paper,
        references=references,
        step_a_cutoff=step_a_cutoff.isoformat(),
    )
    step_a_visible = step_a_visible_entries(context, cutoff=effective_step_a_cutoff)
    if len(step_a_visible) < MIN_REFERENCE_COUNT:
        raise ValueError(
            f"Only {len(step_a_visible)} references are published strictly before the seed "
            f"paper date ({effective_step_a_cutoff.isoformat()}); need at least "
            f"{MIN_REFERENCE_COUNT} for Step A."
        )

    resolved_count = sum(1 for entry in references if entry.resolved is not None)
    if resolved_count < MIN_REFERENCE_COUNT:
        raise ValueError(
            f"Could only resolve {resolved_count} references; "
            f"need at least {MIN_REFERENCE_COUNT}."
        )

    return context


def resolve_seed_step_a_cutoff(
    seed_paper: PaperRecord,
    *,
    seed_paper_ref: str,
    settings: Settings | None = None,
) -> date:
    del settings  # reserved for future metadata lookups
    if seed_paper.published:
        return parse_cutoff_date(seed_paper.published)

    if is_local_paper_ref(seed_paper_ref):
        local_date = _resolve_publication_date_from_local_upload(seed_paper_ref)
        if local_date is not None:
            return local_date

    match = search_crossref_by_title(seed_paper.title)
    if match is not None and match.published:
        return parse_cutoff_date(match.published)

    if is_local_paper_ref(seed_paper_ref):
        inferred_year = _infer_publication_year_from_local_pdf(seed_paper_ref)
        if inferred_year is not None:
            return date(inferred_year, 1, 1)

    raise ValueError(
        "Could not determine the seed paper publication date. "
        "Step A requires a publication date to hide contemporaneous and future literature."
    )


def is_step_a_visible(record: PaperRecord, cutoff: date) -> bool:
    if not record.published:
        return False
    return is_before_cutoff(record.published, cutoff)


def step_a_visible_entries(
    context: ReferenceContext,
    *,
    cutoff: date | None = None,
) -> list[ReferenceEntry]:
    if cutoff is None:
        if not context.step_a_cutoff:
            return [entry for entry in context.references if entry.resolved is not None]
        cutoff = parse_cutoff_date(context.step_a_cutoff)
    visible: list[ReferenceEntry] = []
    for entry in context.references:
        if entry.resolved is None:
            continue
        if is_step_a_visible(entry.resolved, cutoff):
            visible.append(entry)
    return visible


def step_a_visible_papers(
    context: ReferenceContext,
    *,
    cutoff: date | None = None,
) -> list[PaperRecord]:
    return [
        entry.resolved
        for entry in step_a_visible_entries(context, cutoff=cutoff)
        if entry.resolved is not None
    ]


def reference_entry_display(
    entry: ReferenceEntry,
    *,
    cutoff: date,
    visible: bool,
) -> dict[str, str | None]:
    if entry.resolved is None:
        return {
            "anonymous_id": entry.anonymous_id,
            "title": _truncate_raw_reference(entry.raw),
            "published": None,
            "url": None,
            "paper_id": None,
            "status": "unresolved",
            "status_detail": entry.resolution_error or "Could not resolve",
        }
    resolved = {
        "anonymous_id": entry.anonymous_id,
        "title": entry.resolved.title,
        "published": entry.resolved.published,
        "url": entry.resolved.url,
        "paper_id": entry.resolved.paper_id,
    }
    if visible:
        return {
            **resolved,
            "status": "visible",
            "status_detail": f"Published before {cutoff.isoformat()}",
        }
    if entry.resolution_error:
        return {
            **resolved,
            "status": "skipped",
            "status_detail": entry.resolution_error,
        }
    return {
        **resolved,
        "status": "after_cutoff",
        "status_detail": f"Published on or after {cutoff.isoformat()}",
    }


def _truncate_raw_reference(raw: str, *, limit: int = 120) -> str:
    text = " ".join(raw.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _resolve_publication_date_from_local_upload(seed_paper_ref: str) -> date | None:
    text = _read_local_upload_text(seed_paper_ref, max_pages=8)
    return publication_date_from_arxiv_text(text)


def _read_local_upload_text(seed_paper_ref: str, *, max_pages: int = 8) -> str:
    upload_id = local_paper_id(seed_paper_ref)
    file_path, _filename = resolve_local_paper_file(upload_id)
    if file_path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path), strict=False)
        chunks: list[str] = []
        for page in reader.pages[:max_pages]:
            chunks.append(page.extract_text() or "")
        return "\n".join(chunks)
    return file_path.read_text(encoding="utf-8", errors="ignore")[:8000]


def _infer_publication_year_from_local_pdf(seed_paper_ref: str) -> int | None:
    text = _read_local_upload_text(seed_paper_ref, max_pages=8)
    years = [int(match) for match in _PUBLICATION_YEAR_RE.findall(text)]
    if not years:
        return None
    current_year = date.today().year
    plausible = [year for year in years if 1990 <= year <= current_year + 1]
    if not plausible:
        return None
    return max(plausible)


def anonymous_reference_block(context: ReferenceContext) -> str:
    lines: list[str] = []
    for entry in step_a_visible_entries(context):
        record = entry.resolved
        if record is None:
            continue
        abstract = record.abstract[:700] + ("..." if len(record.abstract) > 700 else "")
        lines.append(
            f"[{entry.anonymous_id}] {record.title}\n"
            f"   Abstract: {abstract}"
        )
    if not lines:
        return "No resolved references."
    return "\n\n".join(lines)


def reference_corpus_block(context: ReferenceContext) -> str:
    from ai_professor.search.agent import SearchAgent

    return SearchAgent.format_evidence_block(context.resolved_papers)


def _dedupe_raw_strings(items: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for item in items:
        key = " ".join(item.split()).lower()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(item.strip())
    return deduped


def merge_with_search_results(
    context: ReferenceContext,
    search_results: list[PaperRecord],
) -> list[PaperRecord]:
    target_id = context.target_paper.paper_id if context.target_paper else None
    filtered = [
        paper
        for paper in search_results
        if target_id is None or paper.paper_id != target_id
    ]
    return dedupe_paper_records(context.resolved_papers + filtered)
