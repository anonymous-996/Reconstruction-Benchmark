"""Pre-run validation for reconstruction benchmark seed papers."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from ai_professor.config import Settings, get_settings
from ai_professor.models.schemas import PaperRecord
from ai_professor.search.arxiv_client import ArxivRateLimitError
from ai_professor.search.local_paper import is_local_paper_ref
from ai_professor.search.openalex_client import count_openalex_step_a_visible
from ai_professor.search.references import (
    MIN_REFERENCE_COUNT,
    collect_reference_queries,
    is_step_a_visible,
    resolve_seed_step_a_cutoff,
)
from ai_professor.search.reference_resolution import resolve_reference_query
from ai_professor.search.seed_paper import resolve_seed_paper
from ai_professor.search.seed_precheck_cache import get_seed_precheck_cache

_STEP_A_RESOLVE_LIMIT = 40
SEED_PRECHECK_MIN_READY_RATIO = 0.7


def is_precheck_launch_ready(ready_count: int, total: int) -> bool:
    """Whether enough seeds passed precheck to launch (≥70% by default)."""
    if total <= 0 or ready_count <= 0:
        return False
    return (ready_count / total) >= SEED_PRECHECK_MIN_READY_RATIO


def _doi_from_record(record: PaperRecord | None) -> str | None:
    if record is None:
        return None
    if record.paper_id.startswith("doi:"):
        return record.paper_id[4:]
    from ai_professor.search.doi import extract_doi_candidates

    for candidate in extract_doi_candidates(record.paper_id):
        return candidate
    for candidate in extract_doi_candidates(record.url or ""):
        return candidate
    return None


def _count_step_a_visible(
    seed_ref: str,
    record: PaperRecord,
    reference_queries: list[str],
    *,
    settings: Settings,
) -> tuple[int, str]:
    cutoff = resolve_seed_step_a_cutoff(record, seed_paper_ref=seed_ref, settings=settings)
    doi = _doi_from_record(record)
    if doi and settings.openalex_enabled:
        openalex_count = count_openalex_step_a_visible(
            f"doi:{doi}",
            cutoff=cutoff,
            settings=settings,
        )
        if openalex_count is not None:
            return openalex_count, cutoff.isoformat()

    precheck_settings = settings.model_copy(update={"reference_resolution_delay_sec": 0.0})
    visible = 0
    resolve_limit = min(len(reference_queries), _STEP_A_RESOLVE_LIMIT)
    for raw in reference_queries[:resolve_limit]:
        try:
            resolved = resolve_reference_query(raw, precheck_settings)
        except ValueError:
            continue
        if is_step_a_visible(resolved, cutoff):
            visible += 1
            if visible >= MIN_REFERENCE_COUNT:
                break
    return visible, cutoff.isoformat()


def _issue_messages(
    *,
    resolved: bool,
    has_doi: bool,
    online_ref_count: int,
    step_a_visible_count: int,
    seed_ref: str,
    error: str | None,
) -> list[str]:
    issues: list[str] = []
    if error:
        issues.append(error)
    if not resolved:
        issues.append(
            "Could not resolve seed paper. Provide an exact title, DOI, URL, or upload a PDF."
        )
    elif not has_doi and not is_local_paper_ref(seed_ref):
        issues.append("Seed paper did not resolve to a DOI.")
    if online_ref_count < MIN_REFERENCE_COUNT:
        issues.append(
            f"Only {online_ref_count} reference(s) found online; need at least {MIN_REFERENCE_COUNT}."
        )
    if step_a_visible_count < MIN_REFERENCE_COUNT:
        issues.append(
            f"Only {step_a_visible_count} reference(s) are published strictly before the seed "
            f"paper date; need at least {MIN_REFERENCE_COUNT} for Step A."
        )
    return issues


def _suggestion_for_issues(issues: list[str], seed_ref: str) -> str | None:
    if not issues:
        return None
    if any("resolve seed paper" in issue.lower() for issue in issues):
        return "Upload the PDF or provide an exact title, DOI, or paper URL."
    if any("reference(s) found online" in issue for issue in issues):
        return "Upload the PDF so references can be extracted from the References section."
    if any("published strictly before" in issue for issue in issues):
        return "Choose an older seed paper or upload a PDF with a broader pre-publication bibliography."
    if any("did not resolve to a DOI" in issue for issue in issues):
        if is_local_paper_ref(seed_ref):
            return None
        return "Provide a DOI or publisher URL, or upload the PDF instead of a plain title."
    return "Fix this seed or replace it before launching the benchmark."


def precheck_seed_paper(
    seed_ref: str,
    *,
    settings: Settings | None = None,
    index: int = 0,
    use_cache: bool = True,
) -> dict[str, Any]:
    settings = settings or get_settings()
    ref = seed_ref.strip()
    cache = get_seed_precheck_cache(settings.data_output_dir) if use_cache else None
    if cache is not None:
        cached = cache.get(ref)
        if cached is not None:
            return {**cached, "seed_ref": ref, "index": index, "from_cache": True}

    record: PaperRecord | None = None
    error: str | None = None
    online_ref_count = 0
    step_a_visible_count = 0
    step_a_cutoff: str | None = None

    try:
        record = resolve_seed_paper(ref, settings)
    except ArxivRateLimitError as exc:
        error = str(exc)
    except ValueError as exc:
        error = str(exc)

    if record is not None and error is None:
        try:
            reference_queries = collect_reference_queries(
                seed_paper_ref=ref,
                settings=settings,
                target_paper=record,
            )
            online_ref_count = len(reference_queries)
            step_a_visible_count, step_a_cutoff = _count_step_a_visible(
                ref,
                record,
                reference_queries,
                settings=settings,
            )
        except ValueError as exc:
            error = str(exc)

    has_doi = _doi_from_record(record) is not None
    resolved = record is not None
    issues = _issue_messages(
        resolved=resolved,
        has_doi=has_doi,
        online_ref_count=online_ref_count,
        step_a_visible_count=step_a_visible_count,
        seed_ref=ref,
        error=error,
    )

    doi_required = not is_local_paper_ref(ref)
    ready = (
        resolved
        and error is None
        and online_ref_count >= MIN_REFERENCE_COUNT
        and step_a_visible_count >= MIN_REFERENCE_COUNT
        and (has_doi or not doi_required)
    )

    result = {
        "seed_ref": ref,
        "index": index,
        "ready": ready,
        "resolved": record is not None,
        "has_doi": has_doi,
        "doi": _doi_from_record(record),
        "paper_id": record.paper_id if record is not None else None,
        "title": record.title if record is not None else None,
        "online_ref_count": online_ref_count,
        "step_a_visible_count": step_a_visible_count,
        "step_a_cutoff": step_a_cutoff,
        "min_required": MIN_REFERENCE_COUNT,
        "issues": issues,
        "suggestion": _suggestion_for_issues(issues, ref),
        "from_cache": False,
    }
    if cache is not None:
        is_rate_limited = bool(
            error and ("rate limit" in error.lower() or "429" in error)
        )
        if not is_rate_limited:
            cache.set(ref, result)
    return result


def precheck_seed_papers_with_progress(
    papers: list[str],
    settings: Settings | None = None,
    *,
    should_cancel: Callable[[], bool] | None = None,
) -> Iterator[dict[str, Any]]:
    settings = settings or get_settings()
    cleaned = [paper.strip() for paper in papers if paper and paper.strip()]
    total = len(cleaned)
    results: list[dict[str, Any]] = []

    for index, paper in enumerate(cleaned):
        if should_cancel and should_cancel():
            ready_count = sum(1 for item in results if item["ready"])
            yield {
                "type": "paused",
                "index": index,
                "total": total,
                "checked": index,
                "ready_count": ready_count,
                "failed_count": index - ready_count,
                "ready_ratio": (ready_count / total) if total else 0.0,
                "all_ready": False,
                "launch_ready": is_precheck_launch_ready(ready_count, total),
                "min_ready_ratio": SEED_PRECHECK_MIN_READY_RATIO,
                "results": results,
            }
            return

        yield {
            "type": "progress",
            "index": index,
            "total": total,
            "checked": index,
            "seed_ref": paper,
        }
        result = precheck_seed_paper(paper, settings=settings, index=index)
        results.append(result)
        yield {
            "type": "checked",
            "index": index,
            "total": total,
            "checked": index + 1,
            **result,
        }

    ready_count = sum(1 for item in results if item["ready"])
    ready_ratio = (ready_count / total) if total else 0.0
    yield {
        "type": "complete",
        "total": total,
        "ready_count": ready_count,
        "failed_count": total - ready_count,
        "ready_ratio": ready_ratio,
        "all_ready": ready_count == total and total > 0,
        "launch_ready": is_precheck_launch_ready(ready_count, total),
        "min_ready_ratio": SEED_PRECHECK_MIN_READY_RATIO,
        "results": results,
    }


def summarize_precheck_results(results: list[dict[str, Any]]) -> str:
    failed = [item for item in results if not item.get("ready")]
    if not failed:
        return f"All {len(results)} seed paper(s) passed precheck."

    lines = [f"{len(failed)} of {len(results)} seed paper(s) failed precheck:"]
    for item in failed[:10]:
        label = item.get("title") or item.get("seed_ref") or "Unknown seed"
        issue = (item.get("issues") or ["Unknown issue"])[0]
        lines.append(f"- {label}: {issue}")
    if len(failed) > 10:
        lines.append(f"- …and {len(failed) - 10} more")
    return "\n".join(lines)
