"""Research-field detection and domain-specific top-venue rules for HindSight."""

from __future__ import annotations

import re
from enum import StrEnum

from ai_professor.models.schemas import PaperRecord, ResearchIdea


class ResearchDomain(StrEnum):
    AI = "ai"
    PHYSICS = "physics"
    CHEMISTRY = "chemistry"
    UNKNOWN = "unknown"


_DOMAIN_KEYWORDS: dict[ResearchDomain, tuple[str, ...]] = {
    ResearchDomain.AI: (
        "machine learning",
        "deep learning",
        "neural network",
        "large language model",
        "language model",
        "transformer",
        "reinforcement learning",
        "computer vision",
        "natural language processing",
        "nlp",
        "llm",
        "diffusion model",
        "generative model",
        "preference optimization",
        "fine-tuning",
        "foundation model",
        "artificial intelligence",
    ),
    ResearchDomain.PHYSICS: (
        "quantum",
        "photon",
        "particle physics",
        "condensed matter",
        "thermodynamics",
        "plasma",
        "optics",
        "gravitational",
        "superconductor",
        "semiconductor physics",
        "spectroscopy",
        "laser",
        "magnetism",
        "astrophysics",
        "cosmology",
        "physical review",
    ),
    ResearchDomain.CHEMISTRY: (
        "chemistry",
        "catalysis",
        "catalyst",
        "synthesis",
        "molecule",
        "molecular",
        "organic chemistry",
        "inorganic chemistry",
        "electrochemistry",
        "polymer",
        "reaction mechanism",
        "chemisorption",
        "spectroscopic",
        "ligand",
        "stoichiometry",
        "jacs",
    ),
}

_AI_VENUE_KEYWORDS = (
    "neurips",
    "nips",
    "icml",
    "iclr",
    "international conference on machine learning",
    "international conference on learning representations",
    "neural information processing systems",
)

_PHYSICS_CHEMISTRY_NATURE_KEYWORDS = (
    "nature",
    "nature physics",
    "nature chemistry",
    "nature materials",
    "nature nanotechnology",
    "nature communications",
    "nature energy",
    "nature photonics",
    "nature catalysis",
    "nature machine intelligence",
)

_PHYSICS_CHEMISTRY_SCIENCE_PATTERNS = (
    "science advances",
    "science robotics",
    "science immunology",
    "science translational medicine",
    "science signaling",
)

_PHYSICS_VENUE_KEYWORDS = (
    "physical review letters",
    "phys. rev. lett",
    "phys rev lett",
    "prl",
    *_PHYSICS_CHEMISTRY_NATURE_KEYWORDS,
    *_PHYSICS_CHEMISTRY_SCIENCE_PATTERNS,
)

_CHEMISTRY_VENUE_KEYWORDS = (
    "journal of the american chemical society",
    "j. am. chem. soc",
    "j am chem soc",
    "jacs",
    *_PHYSICS_CHEMISTRY_NATURE_KEYWORDS,
    *_PHYSICS_CHEMISTRY_SCIENCE_PATTERNS,
)

_DOMAIN_VENUE_KEYWORDS: dict[ResearchDomain, tuple[str, ...]] = {
    ResearchDomain.AI: _AI_VENUE_KEYWORDS,
    ResearchDomain.PHYSICS: _PHYSICS_VENUE_KEYWORDS,
    ResearchDomain.CHEMISTRY: _CHEMISTRY_VENUE_KEYWORDS,
}


def detect_research_domain(text: str) -> ResearchDomain:
    normalized = _normalize_text(text)
    if not normalized:
        return ResearchDomain.UNKNOWN

    scores = {
        domain: _keyword_score(normalized, keywords)
        for domain, keywords in _DOMAIN_KEYWORDS.items()
    }
    best_domain = max(scores, key=scores.get)
    best_score = scores[best_domain]
    if best_score <= 0:
        return ResearchDomain.UNKNOWN

    ranked = sorted(scores.values(), reverse=True)
    if len(ranked) > 1 and ranked[0] == ranked[1]:
        return ResearchDomain.UNKNOWN
    return best_domain


def detect_domain_from_idea(idea: ResearchIdea) -> ResearchDomain:
    text = "\n".join(
        part
        for part in (
            idea.title,
            idea.summary,
            idea.problem_gap,
            idea.proposed_approach,
            idea.expected_contribution,
        )
        if part
    )
    return detect_research_domain(text)


def detect_domain_from_paper(paper: PaperRecord) -> ResearchDomain:
    text = "\n".join(part for part in (paper.title, paper.abstract, paper.venue or "") if part)
    return detect_research_domain(text)


def is_top_venue(venue: str | None, domain: ResearchDomain) -> bool:
    if not venue or domain == ResearchDomain.UNKNOWN:
        return False
    normalized = _normalize_text(venue)
    keywords = _DOMAIN_VENUE_KEYWORDS.get(domain, ())
    if not keywords:
        return False

    if domain in {ResearchDomain.PHYSICS, ResearchDomain.CHEMISTRY}:
        if _is_science_journal(normalized):
            return True
        if _is_nature_journal(normalized):
            return True

    return any(_keyword_in_text(normalized, keyword) for keyword in keywords)


def domain_label(domain: ResearchDomain) -> str:
    return {
        ResearchDomain.AI: "artificial intelligence",
        ResearchDomain.PHYSICS: "physics",
        ResearchDomain.CHEMISTRY: "chemistry",
        ResearchDomain.UNKNOWN: "unclassified",
    }[domain]


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _keyword_score(text: str, keywords: tuple[str, ...]) -> int:
    return sum(1 for keyword in keywords if _keyword_in_text(text, keyword))


def _keyword_in_text(text: str, keyword: str) -> bool:
    if " " in keyword:
        return keyword in text
    return re.search(rf"\b{re.escape(keyword)}\b", text) is not None


def _is_nature_journal(normalized: str) -> bool:
    if normalized == "nature":
        return True
    return normalized.startswith("nature ")


def _is_science_journal(normalized: str) -> bool:
    if re.search(r"\bcomputer science\b", normalized):
        return False
    if normalized == "science":
        return True
    if normalized.startswith("science "):
        return True
    return normalized in set(_PHYSICS_CHEMISTRY_SCIENCE_PATTERNS)
