"""Tests for ArXiv rate-limit handling."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import arxiv
import pytest
from arxiv import HTTPError

from ai_professor.search import arxiv_client
from ai_professor.search.arxiv_client import (
    ArxivRateLimitError,
    fetch_arxiv_paper,
    search_arxiv,
)


def _http_429(url: str = "https://export.arxiv.org/api/query") -> HTTPError:
    return HTTPError(url, 0, 429)


@pytest.fixture(autouse=True)
def _reset_arxiv_client() -> None:
    arxiv_client._circuit.record_success()
    arxiv_client._arxiv_client = None


@patch("ai_professor.search.arxiv_client._get_client")
def test_search_arxiv_returns_empty_on_rate_limit(mock_get_client) -> None:
    client = MagicMock()
    client.results.side_effect = _http_429()
    mock_get_client.return_value = client

    with patch("ai_professor.search.arxiv_client.time.sleep"):
        results = search_arxiv(["machine", "learning"], max_results=10)
    assert results == []


@patch("ai_professor.search.arxiv_client._get_client")
def test_fetch_arxiv_paper_raises_on_rate_limit(mock_get_client) -> None:
    client = MagicMock()
    client.results.side_effect = _http_429()
    mock_get_client.return_value = client

    with patch("ai_professor.search.arxiv_client.time.sleep"):
        with pytest.raises(ArxivRateLimitError):
            fetch_arxiv_paper("arxiv:2203.01512v1")


@patch("ai_professor.search.arxiv_client._get_client")
def test_search_arxiv_retries_before_giving_up(mock_get_client) -> None:
    client = MagicMock()
    result = arxiv.Result(
        entry_id="https://arxiv.org/abs/2401.12345",
        title="Machine Learning Potentials",
        summary="Abstract text.",
    )
    client.results.side_effect = [_http_429(), iter([result])]
    mock_get_client.return_value = client

    with patch("ai_professor.search.arxiv_client.time.sleep"):
        results = search_arxiv(["machine", "learning"], max_results=5)

    assert len(results) == 1
    assert results[0].paper_id == "arxiv:2401.12345"
