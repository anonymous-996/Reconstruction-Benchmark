"""Tests for OpenAlex, DBLP, and OpenReview clients."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from ai_professor.models.schemas import PaperRecord
from ai_professor.search.dblp_client import search_dblp_by_title
from ai_professor.search.openalex_client import (
    fetch_openalex_reference_strings,
    search_openalex_by_title,
)
from ai_professor.search.openreview_client import search_openreview_by_title
from ai_professor.search.reference_resolution import resolve_reference_query


def test_search_openalex_by_title() -> None:
    payload = {
        "results": [
            {
                "id": "https://openalex.org/W123",
                "display_name": "Attention Is All You Need",
                "publication_year": 2017,
                "doi": "https://doi.org/10.48550/arxiv.1706.03762",
                "authorships": [{"author": {"display_name": "Ashish Vaswani"}}],
            }
        ]
    }
    with patch("ai_professor.search.openalex_client.httpx.get") as mock_get:
        mock_get.return_value.json.return_value = payload
        mock_get.return_value.raise_for_status.return_value = None
        record = search_openalex_by_title("Attention Is All You Need")
    assert record is not None
    assert record.paper_id.startswith("doi:")
    assert record.source == "openalex"


def test_fetch_openalex_reference_strings_batches_referenced_works() -> None:
    work_payload = {
        "id": "https://openalex.org/W1",
        "display_name": "Seed Paper",
        "doi": "https://doi.org/10.1234/example",
        "referenced_works": [
            "https://openalex.org/W2",
            "https://openalex.org/W3",
        ],
    }
    batch_payload = {
        "results": [
            {
                "display_name": "Paper Two",
                "publication_year": 2020,
                "doi": "https://doi.org/10.1234/two",
                "authorships": [{"author": {"display_name": "A Author"}}],
            },
            {
                "display_name": "Paper Three",
                "publication_year": 2021,
                "doi": "https://doi.org/10.1234/three",
                "authorships": [{"author": {"display_name": "B Author"}}],
            },
        ]
    }

    def fake_get(url, **kwargs):
        from unittest.mock import MagicMock

        response = MagicMock()
        response.raise_for_status.return_value = None
        if url.endswith("/works/https://doi.org/10.1234/example"):
            if kwargs.get("params", {}).get("select") == "referenced_works":
                response.json.return_value = {"referenced_works": work_payload["referenced_works"]}
            else:
                response.json.return_value = work_payload
        else:
            response.json.return_value = batch_payload
        return response

    with patch("ai_professor.search.openalex_client.httpx.get", side_effect=fake_get):
        refs = fetch_openalex_reference_strings("doi:10.1234/example")

    assert len(refs) == 2
    assert "Paper Two" in refs[0]


def test_search_dblp_by_title() -> None:
    payload = {
        "result": {
            "hits": {
                "hit": [
                    {
                        "@id": "123",
                        "info": {
                            "title": "Attention Is All You Need",
                            "year": "2017",
                            "authors": {"author": ["Ashish Vaswani"]},
                            "url": "https://dblp.org/rec/conf/nips/VaswaniSPUJGKP17",
                        },
                    }
                ]
            }
        }
    }
    with patch("ai_professor.search.dblp_client.httpx.get") as mock_get:
        mock_get.return_value.json.return_value = payload
        mock_get.return_value.raise_for_status.return_value = None
        record = search_dblp_by_title("Attention Is All You Need")
    assert record is not None
    assert record.source == "dblp"


def test_search_openreview_by_title() -> None:
    payload = {
        "notes": [
            {
                "id": "note-1",
                "forum": "forum-1",
                "content": {
                    "title": {"value": "Attention Is All You Need"},
                    "authors": {"value": ["Ashish Vaswani"]},
                    "abstract": {"value": "Abstract text"},
                    "pdf": {"value": "/pdf/abc.pdf"},
                },
                "cdate": 1_483_228_800_000,
            }
        ]
    }
    with patch("ai_professor.search.openreview_client.httpx.get") as mock_get:
        mock_get.return_value.json.return_value = payload
        mock_get.return_value.raise_for_status.return_value = None
        record = search_openreview_by_title("Attention Is All You Need")
    assert record is not None
    assert record.source == "openreview"
    assert record.paper_id == "openreview:forum-1"
    # Recent ICML/ICLR submissions vanish when source=forum is set.
    assert mock_get.call_args.kwargs["params"] == {"term": "Attention Is All You Need", "limit": 10}


def test_download_openreview_pdf_bytes() -> None:
    from ai_professor.search.openreview_client import download_openreview_pdf_bytes

    pdf_response = MagicMock()
    pdf_response.status_code = 200
    pdf_response.content = b"%PDF-1.4 demo"
    pdf_response.raise_for_status.return_value = None

    meta_response = MagicMock()
    meta_response.raise_for_status.return_value = None
    meta_response.json.return_value = {
        "notes": [
            {
                "id": "forum-1",
                "forum": "forum-1",
                "content": {"pdf": {"value": "/pdf/abc.pdf"}},
            }
        ]
    }

    with patch(
        "ai_professor.search.openreview_client.httpx.get",
        side_effect=[meta_response, pdf_response],
    ):
        data = download_openreview_pdf_bytes("forum-1")
    assert data == b"%PDF-1.4 demo"


def test_resolve_reference_query_uses_openalex_fallback(
    monkeypatch,
) -> None:
    record = PaperRecord(
        paper_id="openalex:W123",
        title="OpenAlex Paper",
        abstract="",
        published="2020",
        source="openalex",
    )
    monkeypatch.setenv("REFERENCE_RESOLUTION_CACHE_ENABLED", "false")
    monkeypatch.setenv("REFERENCE_RESOLUTION_DELAY_SEC", "0")

    with patch(
        "ai_professor.search.reference_resolution._resolve_via_doi_candidates",
        return_value=None,
    ), patch(
        "ai_professor.search.reference_resolution._resolve_via_extracted_arxiv",
        return_value=None,
    ), patch(
        "ai_professor.search.reference_resolution.resolve_arxiv_seed_paper",
        side_effect=ValueError("missing"),
    ), patch(
        "ai_professor.search.reference_resolution._resolve_via_semantic_scholar",
        return_value=None,
    ), patch(
        "ai_professor.search.reference_resolution._resolve_via_crossref",
        return_value=None,
    ), patch(
        "ai_professor.search.reference_resolution._resolve_via_openalex",
        return_value=record,
    ):
        resolved = resolve_reference_query("OpenAlex Paper, 2020")

    assert resolved.paper_id == "openalex:W123"
