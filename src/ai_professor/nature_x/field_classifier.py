"""Classify Nature papers into automation fields."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ai_professor.nature_x.models import AUTO_FIELDS

_JOURNAL_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"machine[- ]intelligence|natmachintell|/nm[ai]\b", re.I), "CS/ML"),
    (re.compile(r"nature[- ]physics|/nphys\b", re.I), "Physics"),
    (re.compile(r"nature[- ]chemistry|/nchem\b", re.I), "Chemistry"),
    (re.compile(r"nature[- ]materials|/nmat\b", re.I), "Materials"),
    (re.compile(r"nature[- ]astronomy|/natastron\b", re.I), "Astronomy"),
    (re.compile(r"nature[- ]medicine|/nm[ed]\b|natmed", re.I), "Medicine"),
    (re.compile(r"nature[- ]biotech|/nbt\b", re.I), "Biology"),
    (re.compile(r"nature[- ]cell|cell biology", re.I), "Biology"),
)

_TITLE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(language model|llm|transformer|neural network|deep learning|"
            r"machine learning|reinforcement learning|computer vision|"
            r"artificial intelligence)\b",
            re.I,
        ),
        "CS/ML",
    ),
    (
        re.compile(
            r"\b(protein|peptide|genome|gene|cell|enzyme|organism|crispr|"
            r"dna|rna|biosynth|microbiom|antibody|receptor)\b",
            re.I,
        ),
        "Biology",
    ),
    (
        re.compile(
            r"\b(quantum|superconduct|photon|spintronic|condensed matter|"
            r"particle physics|gravitational)\b",
            re.I,
        ),
        "Physics",
    ),
    (
        re.compile(
            r"\b(catalyst|catalysis|molecule|organic synthesis|electrochem|"
            r"polymer chemistry|chemical)\b",
            re.I,
        ),
        "Chemistry",
    ),
    (
        re.compile(
            r"\b(battery|perovskite|memristor|metamaterial|nanomaterial|"
            r"thin film|alloy|ceramics)\b",
            re.I,
        ),
        "Materials",
    ),
    (
        re.compile(
            r"\b(exoplanet|galaxy|black hole|astrophys|astronomy|asteroid|"
            r"cosmology|telescope|supernova)\b",
            re.I,
        ),
        "Astronomy",
    ),
    (
        re.compile(
            r"\b(clinical|patient|therapeutic|disease|cancer|immuno|"
            r"vaccine|medical|medicine|trial)\b",
            re.I,
        ),
        "Medicine",
    ),
)


@dataclass(frozen=True)
class FieldClassification:
    field: str | None
    confidence: float
    reason: str
    needs_review: bool

    @property
    def auto_accept(self) -> bool:
        return bool(self.field) and self.field in AUTO_FIELDS and not self.needs_review


def classify_paper_field(
    *,
    title: str | None = None,
    abstract: str | None = None,
    paper_url: str | None = None,
    post_text: str | None = None,
) -> FieldClassification:
    blob_parts = [paper_url or "", title or "", abstract or "", post_text or ""]
    journal_blob = " | ".join(blob_parts[:2])
    for pattern, field in _JOURNAL_RULES:
        if pattern.search(journal_blob):
            return FieldClassification(
                field=field,
                confidence=0.92,
                reason=f"Matched journal/URL heuristic → {field}",
                needs_review=False,
            )

    text_blob = " | ".join(p for p in blob_parts if p.strip())
    if not text_blob.strip():
        return FieldClassification(
            field=None,
            confidence=0.0,
            reason="No title/abstract/URL available for classification",
            needs_review=True,
        )

    hits: list[tuple[str, str]] = []
    for pattern, field in _TITLE_RULES:
        if pattern.search(text_blob):
            hits.append((field, pattern.pattern))

    if not hits:
        return FieldClassification(
            field=None,
            confidence=0.2,
            reason="No field heuristic matched; needs human review",
            needs_review=True,
        )

    # Prefer first strong hit; if multiple distinct fields, force review.
    fields = []
    for field, _ in hits:
        if field not in fields:
            fields.append(field)
    if len(fields) > 1:
        return FieldClassification(
            field=None,
            confidence=0.45,
            reason=f"Ambiguous field signals: {', '.join(fields)}",
            needs_review=True,
        )

    field = fields[0]
    return FieldClassification(
        field=field,
        confidence=0.75,
        reason=f"Matched keyword heuristic → {field}",
        needs_review=field not in AUTO_FIELDS,
    )
