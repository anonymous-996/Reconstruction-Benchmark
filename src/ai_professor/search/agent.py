"""Search agent combining ArXiv and Semantic Scholar."""

from __future__ import annotations

import hashlib
import logging
import threading
from datetime import date

from ai_professor.config import Settings
from ai_professor.evaluation.embedding import get_specter2_encoder
from ai_professor.models.enums import HindSightSimilarityBackend
from ai_professor.models.schemas import PaperRecord, ResearchIdea
from ai_professor.search.arxiv_client import build_query_from_text, search_arxiv
from ai_professor.search.dates import (
    is_before_cutoff,
    is_within_window,
    parse_cutoff_date,
)
from ai_professor.search.paper_identity import dedupe_paper_records
from ai_professor.search.rerank import rerank_papers_by_similarity
from ai_professor.search.semantic_scholar_client import SemanticScholarClient
from ai_professor.evaluation.hindsight import ground_truth_window_end, idea_document

logger = logging.getLogger(__name__)


class SearchAgent:
    def __init__(
        self,
        settings: Settings,
        *,
        literature_cutoff: date | str | None = None,
    ) -> None:
        self._settings = settings
        self._s2 = SemanticScholarClient(settings)
        self._merged_cache: dict[str, list[PaperRecord]] = {}
        self._cache_lock = threading.Lock()
        self._literature_cutoff = (
            parse_cutoff_date(literature_cutoff) if literature_cutoff is not None else None
        )

    def close(self) -> None:
        self._s2.close()

    def find_similar_work(
        self,
        *,
        seed_text: str,
        idea_text: str | None = None,
        purpose: str = "novelty",
    ) -> list[PaperRecord]:
        query_text = "\n".join(part for part in (seed_text, idea_text) if part)
        keywords = build_query_from_text(seed_text, idea_text or "")
        return self._search_merged(
            keywords,
            query_text=query_text,
            cache_tag=f"similar:{purpose}",
        )

    def find_feasibility_evidence(self, dependencies: list[str], idea_summary: str) -> list[PaperRecord]:
        query_text = " ".join(dependencies) + " " + idea_summary
        keywords = build_query_from_text(query_text)
        return self._search_merged(keywords, query_text=query_text, cache_tag="feasibility")

    def find_importance_evidence(self, domain_text: str) -> list[PaperRecord]:
        query_text = "\n".join(
            (domain_text, "bottleneck", "open problem", "challenge"),
        )
        keywords = build_query_from_text(domain_text, "bottleneck", "open problem", "challenge")
        return self._search_merged(keywords, query_text=query_text, cache_tag="importance")

    def find_future_papers(
        self,
        idea: ResearchIdea,
        *,
        cutoff: date | str,
        window_days: int | None = None,
    ) -> list[PaperRecord]:
        cutoff_date = parse_cutoff_date(cutoff)
        days = window_days or self._settings.hindsight_ground_truth_days
        window_end = ground_truth_window_end(cutoff_date, days=days)
        query_text = idea_document(idea)
        keywords = build_query_from_text(query_text)
        records = self._search_merged(
            keywords,
            query_text=query_text,
            cache_tag="future",
            published_after=cutoff_date,
            published_before=window_end,
            apply_literature_cutoff=False,
        )
        return records

    def _search_merged(
        self,
        keywords: list[str],
        *,
        query_text: str,
        cache_tag: str,
        published_after: date | None = None,
        published_before: date | None = None,
        apply_literature_cutoff: bool = True,
    ) -> list[PaperRecord]:
        cutoff_key = self._literature_cutoff.isoformat() if self._literature_cutoff else ""
        after_key = published_after.isoformat() if published_after else ""
        before_key = published_before.isoformat() if published_before else ""
        query_digest = hashlib.sha256(query_text.encode("utf-8")).hexdigest()[:16]
        backend_key = self._settings.evidence_similarity_backend.value
        cache_key = (
            f"{cache_tag}:{backend_key}:{cutoff_key}:{after_key}:{before_key}:"
            f"{query_digest}:{'|'.join(keywords)}"
        )
        with self._cache_lock:
            cached = self._merged_cache.get(cache_key)
            if cached is not None:
                return [record.model_copy(deep=True) for record in cached]

        max_results = self._settings.evidence_search_max_results
        arxiv_hits = search_arxiv(keywords, max_results=max_results)
        if not arxiv_hits:
            logger.info("ArXiv returned no results for evidence search; relying on Semantic Scholar.")

        s2_hits: list[PaperRecord] = []
        if self._s2.is_available:
            if arxiv_hits:
                s2_hits = self._s2.enrich_arxiv_records(arxiv_hits, keywords)
            if not s2_hits:
                s2_hits = self._s2.search(keywords, limit=max_results)

        merged = dedupe_paper_records(arxiv_hits + s2_hits)
        merged = self._apply_temporal_filters(
            merged,
            published_after=published_after,
            published_before=published_before,
            apply_literature_cutoff=apply_literature_cutoff,
        )
        merged = self._rerank_if_enabled(query_text, merged)
        with self._cache_lock:
            self._merged_cache[cache_key] = merged
        return [record.model_copy(deep=True) for record in merged]

    def _rerank_if_enabled(
        self,
        query_text: str,
        papers: list[PaperRecord],
    ) -> list[PaperRecord]:
        backend = self._settings.evidence_similarity_backend
        if backend == HindSightSimilarityBackend.KEYWORD:
            return papers
        logger.info("Loading embedding model for evidence reranking")
        encoder = get_specter2_encoder(self._settings)
        return rerank_papers_by_similarity(
            query_text,
            papers,
            backend=backend,
            encoder=encoder,
        )

    def _apply_temporal_filters(
        self,
        records: list[PaperRecord],
        *,
        published_after: date | None,
        published_before: date | None,
        apply_literature_cutoff: bool = True,
    ) -> list[PaperRecord]:
        filtered: list[PaperRecord] = []
        for record in records:
            if (
                apply_literature_cutoff
                and self._literature_cutoff is not None
                and not is_before_cutoff(record.published, self._literature_cutoff)
            ):
                continue
            if published_after is not None or published_before is not None:
                start = published_after or date.min
                end = published_before or date.max
                if not is_within_window(record.published, start=start, end=end):
                    continue
            filtered.append(record)
        return filtered

    @staticmethod
    def format_evidence_block(records: list[PaperRecord]) -> str:
        if not records:
            return "No retrieved papers."
        lines: list[str] = []
        for index, record in enumerate(records, start=1):
            abstract = record.abstract[:700] + ("..." if len(record.abstract) > 700 else "")
            published = f" | Published: {record.published}" if record.published else ""
            lines.append(
                f"{index}. [{record.paper_id}] {record.title}\n"
                f"   Source: {record.source} | Score: {record.relevance_score:.2f}{published}\n"
                f"   Abstract: {abstract}"
            )
        return "\n\n".join(lines)
