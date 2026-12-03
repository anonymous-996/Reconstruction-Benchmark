"""Keyword extraction and relevance scoring for paper matching."""

from __future__ import annotations

import re
from collections import Counter

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "for", "on", "with", "by",
    "is", "are", "was", "were", "be", "been", "being", "that", "this", "these",
    "those", "we", "our", "their", "its", "as", "at", "from", "into", "via",
    "using", "use", "based", "can", "may", "such", "than", "also", "through",
    "paper", "method", "methods", "approach", "model", "models", "learning",
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\-\+]{1,}", text.lower())
    return [token for token in tokens if token not in STOPWORDS and len(token) > 2]


def extract_keywords(*texts: str, top_k: int = 24) -> list[str]:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(tokenize(text))
    return [word for word, _ in counter.most_common(top_k)]


def keyword_overlap_score(query_keywords: list[str], title: str, abstract: str) -> float:
    if not query_keywords:
        return 0.0
    doc_tokens = set(tokenize(f"{title} {abstract}"))
    query_set = set(query_keywords)
    overlap = len(query_set & doc_tokens)
    return overlap / max(len(query_set), 1)


def title_similarity_score(query: str, candidate_title: str) -> float:
    """Jaccard similarity over title tokens (case-insensitive)."""
    query_tokens = set(tokenize(query))
    title_tokens = set(tokenize(candidate_title))
    if not query_tokens or not title_tokens:
        return 0.0
    return len(query_tokens & title_tokens) / len(query_tokens | title_tokens)
