"""Layout helpers for categorized run directories under ``logs/`` and ``artifacts/``.

On-disk layout::

    logs/
      generation/default/<run_id>/
      generation/hindsight/<run_id>/
      generation/x/<run_id>/
      reconstruction/default/<run_id>/
      reconstruction/multi_agent/<run_id>/

Legacy flat ``logs/<run_id>/`` directories are still resolved for compatibility.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from ai_professor.models.enums import (
    EvaluationMode,
    InputMode,
    ReconstructionMode,
    is_reconstruction_mode,
    normalize_input_mode,
    normalize_reconstruction_mode,
)

RUN_CATEGORIES: tuple[str, ...] = (
    "generation/default",
    "generation/hindsight",
    "generation/x",
    "reconstruction/default",
    "reconstruction/multi_agent",
)

_RUN_ID_RE = re.compile(r"^\d{8}T\d{6}Z-[0-9a-f]{6}$", re.IGNORECASE)


def is_run_id(name: str) -> bool:
    return bool(_RUN_ID_RE.match(str(name).strip()))


def category_for_run(
    *,
    input_mode: str | InputMode | None = None,
    evaluation_mode: str | EvaluationMode | None = None,
    reconstruction_mode: str | ReconstructionMode | None = None,
) -> str:
    """Return category path segment for a new or classified run."""
    try:
        normalized_input = (
            InputMode.GENERATION if input_mode is None else normalize_input_mode(input_mode)
        )
    except ValueError:
        normalized_input = InputMode.GENERATION

    if is_reconstruction_mode(normalized_input):
        mode = normalize_reconstruction_mode(reconstruction_mode)
        if mode == ReconstructionMode.MULTI_AGENT:
            return "reconstruction/multi_agent"
        return "reconstruction/default"

    eval_text = (
        EvaluationMode.DEFAULT.value
        if evaluation_mode is None
        else str(evaluation_mode).strip().lower()
    )
    if eval_text == EvaluationMode.HINDSIGHT.value:
        return "generation/hindsight"
    if eval_text == EvaluationMode.X.value:
        return "generation/x"
    return "generation/default"


def infer_category(root: Path, run_id: str) -> str | None:
    """Return category for an existing run under ``root``, if categorized."""
    found = resolve_run_dir(root, run_id)
    if found is None:
        return None
    try:
        rel = found.relative_to(root)
    except ValueError:
        return None
    if len(rel.parts) >= 3:
        category = f"{rel.parts[0]}/{rel.parts[1]}"
        if category in RUN_CATEGORIES:
            return category
    return None


def category_dir(root: Path, category: str) -> Path:
    if category not in RUN_CATEGORIES:
        raise ValueError(f"Unknown run category: {category}")
    return root / category


def ensure_category_dirs(root: Path) -> None:
    for category in RUN_CATEGORIES:
        (root / category).mkdir(parents=True, exist_ok=True)


def resolve_run_dir(root: Path, run_id: str) -> Path | None:
    """Locate an existing run directory under categorized or legacy flat layout."""
    rid = str(run_id).strip()
    if not rid:
        return None
    legacy = root / rid
    if legacy.is_dir():
        return legacy
    for category in RUN_CATEGORIES:
        candidate = root / category / rid
        if candidate.is_dir():
            return candidate
    return None


def allocate_run_dir(root: Path, run_id: str, *, category: str, create: bool = True) -> Path:
    """Return the categorized path for ``run_id``, creating it when requested."""
    path = category_dir(root, category) / run_id
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def run_dir(
    root: Path,
    run_id: str,
    *,
    category: str | None = None,
    create: bool = False,
) -> Path:
    """Resolve an existing run dir, or allocate under ``category`` / legacy flat path."""
    existing = resolve_run_dir(root, run_id)
    if existing is not None:
        return existing
    if category:
        return allocate_run_dir(root, run_id, category=category, create=create)
    path = root / run_id
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def iter_run_dirs(root: Path) -> Iterator[Path]:
    """Yield run directories (categorized first, then legacy flat)."""
    if not root.exists():
        return
    seen: set[str] = set()
    for category in RUN_CATEGORIES:
        cat_dir = root / category
        if not cat_dir.is_dir():
            continue
        for child in sorted(cat_dir.iterdir(), reverse=True):
            if child.is_dir() and is_run_id(child.name) and child.name not in seen:
                seen.add(child.name)
                yield child
    for child in sorted(root.iterdir(), reverse=True):
        if child.is_dir() and is_run_id(child.name) and child.name not in seen:
            seen.add(child.name)
            yield child


def iter_run_marker_files(root: Path, filename: str) -> Iterator[Path]:
    """Yield ``filename`` markers under each discovered run directory."""
    for directory in iter_run_dirs(root):
        path = directory / filename
        if path.is_file():
            yield path


def resolve_artifacts_dir(artifacts_root: Path, run_id: str) -> Path | None:
    return resolve_run_dir(artifacts_root, run_id)


def artifacts_dir(
    artifacts_root: Path,
    run_id: str,
    *,
    category: str | None = None,
    create: bool = False,
) -> Path:
    return run_dir(artifacts_root, run_id, category=category, create=create)
