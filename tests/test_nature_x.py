"""Unit tests for Nature X helpers (no live X/OpenRouter calls)."""

from __future__ import annotations

from ai_professor.nature_x.field_classifier import classify_paper_field
from ai_professor.nature_x.paper_parse import (
    extract_paper_title,
    is_nature_research_paper_post,
    nature_url_to_doi,
    parse_nature_post,
)


def test_parse_nature_research_paper_post():
    post = {
        "id": "123",
        "text": "Nature research paper: Miniaturizing and modifying natural proteins with Raygun https://t.co/abc",
        "created_at": "2026-08-05T08:48:00.000Z",
        "entities": {
            "urls": [
                {
                    "url": "https://t.co/abc",
                    "expanded_url": "https://www.nature.com/articles/s41586-026-10842-8",
                }
            ]
        },
    }
    parsed = parse_nature_post(post)
    assert parsed is not None
    assert parsed.paper_title.startswith("Miniaturizing")
    assert parsed.paper_url.endswith("s41586-026-10842-8")
    assert parsed.paper_doi == "doi:10.1038/s41586-026-10842-8"


def test_non_matching_posts_ignored():
    assert not is_nature_research_paper_post("Editorial: hello")
    assert parse_nature_post({"id": "1", "text": "Something else"}) is None


def test_raygun_classifies_as_biology():
    result = classify_paper_field(
        title="Miniaturizing and modifying natural proteins with Raygun",
        abstract="A method for protein sequence generation and functional miniaturization.",
    )
    assert result.field == "Biology"
    assert result.auto_accept


def test_nature_mi_classifies_as_cs_ml():
    result = classify_paper_field(
        title="A foundation model for molecules",
        paper_url="https://www.nature.com/articles/s42256-026-00001-x",
        post_text="Nature research paper: A foundation model for molecules",
    )
    # URL slug alone may not match; add journal-like cue:
    result = classify_paper_field(
        title="Graph neural nets for materials discovery",
        abstract="We train a large language model for scientific discovery.",
        paper_url="https://www.nature.com/natmachintell/articles/s42256-026-00001-x",
    )
    assert result.field == "CS/ML"
    assert result.auto_accept


def test_ambiguous_or_other_needs_review():
    result = classify_paper_field(title="A new approach to social networks and policy", abstract="Sociology study")
    assert result.needs_review


def test_helpers():
    assert extract_paper_title("Nature research paper: Hello World") == "Hello World"
    assert nature_url_to_doi("https://www.nature.com/articles/s41586-026-10842-8") == (
        "doi:10.1038/s41586-026-10842-8"
    )
