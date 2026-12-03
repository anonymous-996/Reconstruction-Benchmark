"""Infer a short research-field label for History sidebar paths."""

from __future__ import annotations

import re
from pathlib import Path

# Explicit stem / token → display label (user-facing Field segment).
_FIELD_TOKEN_LABELS: tuple[tuple[str, str], ...] = (
    ("nature_physics", "Physics"),
    ("nature_chemistry", "Chemistry"),
    ("nature_materials", "Materials"),
    ("nature_astronomy", "Astronomy"),
    ("nature_medicine", "Medicine"),
    ("icml", "ML"),
    ("neurips", "ML"),
    ("nips", "ML"),
    ("iclr", "ML"),
    ("acl", "ML"),
    ("emnlp", "ML"),
    ("cvpr", "ML"),
    ("aaai", "ML"),
    ("machine_learning", "ML"),
    ("machine-learning", "ML"),
)

_TITLE_FIELD_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(language model|llm|memorize|transformer|neural)\b", re.I), "ML"),
    (re.compile(r"\b(quantum|physics)\b", re.I), "Physics"),
    (re.compile(r"\b(catalyst|chemistry|chemical)\b", re.I), "Chemistry"),
    (re.compile(r"\b(memristor|materials?)\b", re.I), "Materials"),
    (re.compile(r"\b(asteroid|nucleobase|astronomy|astrophysics)\b", re.I), "Astronomy"),
    (re.compile(r"\b(medical|medicine|clinical)\b", re.I), "Medicine"),
)

_ARTIFACT_PREFIX_RE = re.compile(
    r"^(?P<prefix>.+?)__reconstruction_benchmark",
    re.IGNORECASE,
)


def _label_from_token(token: str) -> str | None:
    text = token.strip().lower().replace(" ", "_")
    if not text:
        return None
    for key, label in _FIELD_TOKEN_LABELS:
        if text == key or text.startswith(f"{key}_") or text.startswith(f"{key}-"):
            return label
        if f"_{key}_" in f"_{text}_" or f"-{key}-" in f"-{text}-":
            return label
    return None


def research_field_from_csv_filename(filename: str | None) -> str | None:
    if not filename:
        return None
    stem = Path(str(filename)).name
    stem = Path(stem).stem
    return _label_from_token(stem)


def research_field_from_run_dir(run_dir: Path | None) -> str | None:
    if run_dir is None or not run_dir.is_dir():
        return None
    for path in sorted(run_dir.iterdir()):
        if not path.is_file():
            continue
        match = _ARTIFACT_PREFIX_RE.match(path.name)
        if match:
            label = _label_from_token(match.group("prefix"))
            if label:
                return label
        label = research_field_from_csv_filename(path.name)
        if label and path.suffix.lower() == ".csv":
            return label
    return None


def research_field_from_text(*texts: str | None) -> str | None:
    blob = " | ".join(str(text).strip() for text in texts if text and str(text).strip())
    if not blob:
        return None
    for pattern, label in _TITLE_FIELD_RULES:
        if pattern.search(blob):
            return label
    return None


def resolve_research_field(
    *,
    seed_csv_filename: str | None = None,
    run_dir: Path | None = None,
    titles: list[str] | None = None,
    seed_query: str | None = None,
) -> str | None:
    """Best-effort Field label for History: e.g. ML, Physics, Chemistry."""
    label = research_field_from_csv_filename(seed_csv_filename)
    if label:
        return label
    label = research_field_from_run_dir(run_dir)
    if label:
        return label
    title_values = list(titles or [])
    return research_field_from_text(*title_values, seed_query)
