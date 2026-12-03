"""Semantic Scholar paper search and ArXiv ID enrichment."""

from __future__ import annotations

import logging
import re
import time
from typing import Any
from urllib.parse import quote

import httpx

from ai_professor.config import Settings
from ai_professor.models.schemas import PaperRecord
from ai_professor.search.circuit_breaker import CircuitBreaker
from ai_professor.search.doi import extract_doi_candidates
from ai_professor.search.keywords import keyword_overlap_score, title_similarity_score

MIN_TITLE_SIMILARITY = 0.8
from ai_professor.search.rate_limit import RateLimiter

logger = logging.getLogger(__name__)

S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_PAPER_URL = "https://api.semanticscholar.org/graph/v1/paper"
S2_BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
PAPER_FIELDS = "title,abstract,authors,year,externalIds,url,openAccessPdf,citationCount,publicationVenue"
REFERENCE_FIELDS = "citedPaper.title,citedPaper.authors,citedPaper.year,citedPaper.externalIds"
ARXIV_ID_RE = re.compile(r"arxiv:(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE)
_ARXIV_DOI_RE = re.compile(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", re.IGNORECASE)
_ARXIV_VERSION_RE = re.compile(r"v\d+$", re.IGNORECASE)


class SemanticScholarClient:
    def __init__(self, settings: Settings) -> None:
        self._enabled = settings.semantic_scholar_enabled
        self._fail_fast_retries = settings.semantic_scholar_fail_fast_retries
        headers = {"User-Agent": "AI-Professor/0.1.0"}
        if settings.semantic_scholar_api_key:
            headers["x-api-key"] = settings.semantic_scholar_api_key
        self._has_api_key = bool(settings.semantic_scholar_api_key)
        self._client = httpx.Client(
            timeout=httpx.Timeout(60.0, connect=20.0),
            proxy=settings.proxy_url,
            headers=headers,
        )
        interval = (
            settings.semantic_scholar_min_interval_sec
            if self._has_api_key
            else settings.semantic_scholar_min_interval_sec * 2.5
        )
        self._rate_limiter = RateLimiter(interval)
        self._circuit = CircuitBreaker(cooldown_seconds=settings.semantic_scholar_cooldown_sec)
        self._cache: dict[str, list[PaperRecord]] = {}
        self._circuit_logged = False

    def close(self) -> None:
        self._client.close()

    @property
    def is_available(self) -> bool:
        return self._enabled and not self._circuit.is_open

    def search(
        self,
        query_keywords: list[str],
        *,
        limit: int = 20,
    ) -> list[PaperRecord]:
        if not self.is_available:
            self._log_circuit_open_once()
            return []
        query = " ".join(query_keywords[:10]) or "machine learning"
        cache_key = f"search:{query}|{limit}"
        if cache_key in self._cache:
            return [record.model_copy(deep=True) for record in self._cache[cache_key]]

        params = {
            "query": query,
            "limit": min(limit, 100),
            "fields": PAPER_FIELDS,
        }
        payload = self._request_with_retry("GET", S2_SEARCH_URL, params=params)
        if payload is None:
            return []

        records = self._parse_results(payload, query_keywords)
        self._cache[cache_key] = records
        return [record.model_copy(deep=True) for record in records]

    def fetch_paper(self, paper_id: str) -> PaperRecord | None:
        """Fetch a single paper by S2 id, e.g. DOI:10.1038/... or CorpusId:123."""
        if not self.is_available:
            self._log_circuit_open_once()
            return None
        cache_key = f"paper:{paper_id}"
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return cached[0].model_copy(deep=True) if cached else None

        encoded_id = quote(paper_id, safe=":.")
        payload = self._request_with_retry(
            "GET",
            f"{S2_PAPER_URL}/{encoded_id}",
            params={"fields": PAPER_FIELDS},
        )
        if not isinstance(payload, dict):
            self._cache[cache_key] = []
            return None
        record = self._to_paper_record(payload)
        self._cache[cache_key] = [record] if record else []
        return record.model_copy(deep=True) if record else None

    def resolve_seed_query(self, query: str) -> PaperRecord | None:
        """Resolve a title, DOI, or publisher URL to a paper record."""
        text = query.strip()
        if not text or not self.is_available:
            if not self.is_available:
                self._log_circuit_open_once()
            return None

        for doi in extract_doi_candidates(text):
            record = self.fetch_paper(f"DOI:{doi}")
            if record is not None:
                return record

        matches = self.search([text], limit=10)
        if not matches:
            return None

        ranked = sorted(
            (
                (title_similarity_score(text, record.title), record)
                for record in matches
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        best_score, best_record = ranked[0]
        if best_score >= MIN_TITLE_SIMILARITY:
            return best_record
        return None

    def fetch_reference_queries(
        self,
        record: PaperRecord,
        *,
        limit: int = 500,
    ) -> list[str]:
        """Return formatted bibliography strings for a resolved seed paper."""
        if not self.is_available:
            self._log_circuit_open_once()
            return []

        lookup_ids = self._reference_lookup_ids_for_record(record)
        if not lookup_ids:
            resolved = self.resolve_seed_query(record.title)
            if resolved is not None:
                lookup_ids = self._reference_lookup_ids_for_record(resolved)
        if not lookup_ids:
            return []

        for lookup_id in lookup_ids:
            queries = self._fetch_references_for_lookup_id(lookup_id, limit=limit)
            if queries:
                return queries
        return []

    def _fetch_references_for_lookup_id(
        self,
        lookup_id: str,
        *,
        limit: int,
    ) -> list[str]:
        queries: list[str] = []
        offset = 0
        page_size = min(1000, limit)
        elided_pdf_url: str | None = None
        while offset < limit:
            payload = self._request_with_retry(
                "GET",
                f"{S2_PAPER_URL}/{quote(lookup_id, safe=':.')}/references",
                params={
                    "fields": REFERENCE_FIELDS,
                    "offset": offset,
                    "limit": page_size,
                },
            )
            if not isinstance(payload, dict):
                break
            if elided_pdf_url is None:
                elided_pdf_url = self._alternate_pdf_url_from_payload(payload)
            items = payload.get("data") or []
            if not items:
                break
            for item in items:
                formatted = self._format_reference_item(item)
                if formatted:
                    queries.append(formatted)
            if len(items) < page_size:
                break
            offset += len(items)

        if queries:
            return queries
        if elided_pdf_url:
            recovered = self._references_from_alternate_pdf(elided_pdf_url)
            if recovered:
                logger.info(
                    "Recovered %d references from Semantic Scholar alternate PDF for %s",
                    len(recovered),
                    lookup_id,
                )
                return recovered[:limit]
        return queries

    @staticmethod
    def _alternate_pdf_url_from_payload(payload: dict[str, Any]) -> str | None:
        """Parse author/arXiv PDF URL when S2 elides the references field."""
        info = payload.get("citingPaperInfo")
        if not isinstance(info, dict):
            return None
        open_access = info.get("openAccessPdf")
        if not isinstance(open_access, dict):
            return None
        direct = (open_access.get("url") or "").strip()
        if direct.startswith("http"):
            return SemanticScholarClient._normalize_pdf_url(direct)
        disclaimer = open_access.get("disclaimer") or ""
        match = re.search(
            r"available at\s+(https?://[^\s,]+)",
            str(disclaimer),
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        return SemanticScholarClient._normalize_pdf_url(match.group(1).rstrip(".,;)"))

    @staticmethod
    def _normalize_pdf_url(url: str) -> str:
        cleaned = url.strip()
        abs_match = re.search(
            r"(?:https?://)?(?:www\.)?arxiv\.org/abs/([^\s?#]+)",
            cleaned,
            flags=re.IGNORECASE,
        )
        if abs_match:
            arxiv_id = abs_match.group(1).removesuffix(".pdf")
            return f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        if cleaned.endswith(".pdf") or "/pdf/" in cleaned or "pdf?" in cleaned.lower():
            return cleaned
        return cleaned

    def _references_from_alternate_pdf(self, pdf_url: str) -> list[str]:
        from ai_professor.search.reference_extraction import extract_references_from_pdf_bytes

        abs_match = re.search(
            r"(?:https?://)?(?:www\.)?arxiv\.org/(?:abs|pdf)/([^\s?#]+?)(?:\.pdf)?$",
            pdf_url,
            flags=re.IGNORECASE,
        )
        data: bytes | None = None
        if abs_match:
            from ai_professor.search.arxiv_client import download_arxiv_pdf_bytes

            data = download_arxiv_pdf_bytes(abs_match.group(1))
        if data is None:
            try:
                response = self._client.get(pdf_url, follow_redirects=True)
                response.raise_for_status()
                data = response.content
            except httpx.HTTPError as exc:
                logger.debug("Failed to download S2 alternate PDF %s: %s", pdf_url, exc)
                return []
        if not data or not data.startswith(b"%PDF"):
            return []
        return extract_references_from_pdf_bytes(data)

    @staticmethod
    def _base_arxiv_id(arxiv_id: str) -> str:
        return _ARXIV_VERSION_RE.sub("", arxiv_id.strip())

    @staticmethod
    def _arxiv_id_from_doi(doi: str) -> str | None:
        match = _ARXIV_DOI_RE.search(doi.strip())
        if match:
            return match.group(1)
        return None

    @staticmethod
    def _reference_lookup_ids_for_record(record: PaperRecord) -> list[str]:
        paper_id = record.paper_id
        candidates: list[str] = []

        if paper_id.startswith("doi:"):
            doi = paper_id[4:]
            arxiv_id = SemanticScholarClient._arxiv_id_from_doi(doi)
            if arxiv_id:
                candidates.append(
                    f"ARXIV:{SemanticScholarClient._base_arxiv_id(arxiv_id)}"
                )
            candidates.append(f"DOI:{doi}")
        elif paper_id.startswith("arxiv:"):
            arxiv_id = SemanticScholarClient._base_arxiv_id(paper_id[6:])
            candidates.append(f"ARXIV:{arxiv_id}")
        elif paper_id.startswith("s2:"):
            candidates.append(paper_id[3:])

        seen: set[str] = set()
        unique: list[str] = []
        for candidate in candidates:
            if candidate not in seen:
                seen.add(candidate)
                unique.append(candidate)
        return unique

    @staticmethod
    def _format_reference_item(item: dict[str, Any]) -> str:
        paper = item.get("citedPaper") if isinstance(item.get("citedPaper"), dict) else item
        title = (paper.get("title") or "").strip()
        if not title:
            return ""
        authors = [
            author.get("name", "").strip()
            for author in (paper.get("authors") or [])
            if author.get("name")
        ]
        year = paper.get("year")
        external = paper.get("externalIds") or {}
        doi = external.get("DOI")
        parts: list[str] = []
        if authors:
            parts.append(", ".join(authors[:6]))
        parts.append(title)
        if year:
            parts.append(str(year))
        if doi:
            parts.append(f"doi:{doi}")
        return ", ".join(parts)

    def enrich_arxiv_records(
        self,
        arxiv_records: list[PaperRecord],
        query_keywords: list[str],
    ) -> list[PaperRecord]:
        """Enrich ArXiv hits via S2 batch lookup (cheaper than keyword search)."""
        if not self.is_available or not arxiv_records:
            self._log_circuit_open_once()
            return []

        arxiv_ids = []
        for record in arxiv_records:
            match = ARXIV_ID_RE.search(record.paper_id)
            if match:
                arxiv_ids.append(
                    f"ARXIV:{SemanticScholarClient._base_arxiv_id(match.group(1))}"
                )

        if not arxiv_ids:
            return []

        cache_key = f"batch:{'|'.join(sorted(arxiv_ids))}"
        if cache_key in self._cache:
            return [record.model_copy(deep=True) for record in self._cache[cache_key]]

        payload = self._request_with_retry(
            "POST",
            f"{S2_BATCH_URL}?fields={PAPER_FIELDS}",
            json_body={"ids": arxiv_ids},
        )
        if payload is None:
            return []

        records = self._parse_batch_results(payload, query_keywords)
        self._cache[cache_key] = records
        return [record.model_copy(deep=True) for record in records]

    def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any] | list[Any] | None:
        max_attempts = self._fail_fast_retries
        for attempt in range(max_attempts):
            self._rate_limiter.wait()
            try:
                if method == "GET":
                    response = self._client.get(url, params=params)
                else:
                    response = self._client.post(url, json=json_body)
                if response.status_code == 429:
                    self._handle_rate_limit(attempt, max_attempts, response)
                    continue
                response.raise_for_status()
                self._circuit.record_success()
                return response.json()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429:
                    self._handle_rate_limit(attempt, max_attempts, exc.response)
                    continue
                logger.warning("Semantic Scholar request failed: %s", exc)
                if self._circuit.record_failure():
                    self._log_circuit_open_once()
                return None
            except httpx.HTTPError as exc:
                logger.warning("Semantic Scholar request failed: %s", exc)
                if attempt + 1 < max_attempts:
                    time.sleep(self._backoff_seconds(attempt))
                    continue
                if self._circuit.record_failure():
                    self._log_circuit_open_once()
                return None

        if self._circuit.record_failure():
            self._log_circuit_open_once()
        return None

    def _handle_rate_limit(
        self,
        attempt: int,
        max_attempts: int,
        response: httpx.Response,
    ) -> None:
        retry_after = self._parse_retry_after(response)
        if attempt + 1 >= max_attempts:
            return
        logger.warning(
            "Semantic Scholar rate limited (429). Retrying in %.1fs (attempt %d/%d).",
            retry_after,
            attempt + 1,
            max_attempts,
        )
        time.sleep(retry_after)

    def _log_circuit_open_once(self) -> None:
        if self._circuit_logged:
            return
        self._circuit_logged = True
        if not self._enabled:
            logger.info("Semantic Scholar disabled by configuration; using ArXiv-only evidence.")
            return
        logger.warning(
            "Semantic Scholar unavailable (rate limit). Skipping further S2 calls for this run; "
            "using ArXiv-only evidence. To retry via another IP, set HTTP_PROXY/HTTPS_PROXY, "
            "or set SEMANTIC_SCHOLAR_ENABLED=false to silence these warnings."
        )

    @staticmethod
    def _parse_retry_after(response: httpx.Response) -> float:
        raw = response.headers.get("Retry-After")
        if raw is None:
            return 3.0
        try:
            return max(float(raw), 1.0)
        except ValueError:
            return 3.0

    @staticmethod
    def _backoff_seconds(attempt: int) -> float:
        return min(1.5 * (2**attempt), 10.0)

    def _parse_results(
        self,
        payload: dict[str, Any],
        query_keywords: list[str],
    ) -> list[PaperRecord]:
        return self._rank_records(payload.get("data", []), query_keywords)

    def _parse_batch_results(
        self,
        payload: list[Any],
        query_keywords: list[str],
    ) -> list[PaperRecord]:
        items = [item for item in payload if item is not None]
        return self._rank_records(items, query_keywords)

    def _rank_records(
        self,
        items: list[dict[str, Any]],
        query_keywords: list[str],
    ) -> list[PaperRecord]:
        records: list[tuple[float, PaperRecord]] = []
        for item in items:
            record = self._to_paper_record(item)
            if record is None:
                continue
            score = keyword_overlap_score(query_keywords, record.title, record.abstract)
            records.append((score, record))
        records.sort(key=lambda pair: pair[0], reverse=True)
        output: list[PaperRecord] = []
        for score, record in records:
            record.relevance_score = score
            output.append(record)
        return output

    @staticmethod
    def _to_paper_record(item: dict[str, Any]) -> PaperRecord | None:
        abstract = (item.get("abstract") or "").strip()
        title = (item.get("title") or "").strip()
        if not title:
            return None
        paper_id = item.get("paperId") or title
        external = item.get("externalIds") or {}
        doi = external.get("DOI")
        arxiv_id = external.get("ArXiv")
        if doi:
            normalized_id = f"doi:{doi}"
        elif arxiv_id:
            normalized_id = f"arxiv:{arxiv_id}"
        else:
            normalized_id = f"s2:{paper_id}"
        authors = [
            author.get("name", "")
            for author in (item.get("authors") or [])
            if author.get("name")
        ]
        url = item.get("url")
        if not url and item.get("openAccessPdf"):
            url = item["openAccessPdf"].get("url")
        venue = item.get("publicationVenue")
        venue_name = venue.get("name") if isinstance(venue, dict) else venue
        citation_count = item.get("citationCount")
        return PaperRecord(
            paper_id=normalized_id,
            title=title,
            abstract=abstract,
            authors=authors,
            published=str(item.get("year")) if item.get("year") else None,
            url=url,
            source="semantic_scholar",
            citation_count=int(citation_count) if citation_count is not None else None,
            venue=str(venue_name) if venue_name else None,
        )
