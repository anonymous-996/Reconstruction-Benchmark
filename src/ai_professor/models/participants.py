"""Dynamic model participant registry for pipeline runs."""

from __future__ import annotations

import math
import re


def normalize_model_id(model_id: str) -> str:
    """Trim whitespace only; preserve OpenRouter router prefixes like '~'."""
    return (model_id or "").strip()


def slug_from_model_id(model_id: str) -> str:
    cleaned = normalize_model_id(model_id)
    if cleaned.startswith("~"):
        cleaned = cleaned[1:].strip()
    slug = cleaned.split("/")[-1].lower()
    slug = re.sub(r"[^a-z0-9-]+", "-", slug).strip("-")
    return slug or "model"


MIN_PARTICIPANTS = 4
RECONSTRUCTION_MIN_PARTICIPANTS = 1
MULTI_AGENT_RECONSTRUCTION_MIN_PARTICIPANTS = MIN_PARTICIPANTS


def min_participants_for_input_mode(
    input_mode: object,
    *,
    reconstruction_mode: object | None = None,
) -> int:
    from ai_professor.models.enums import (
        InputMode,
        ReconstructionMode,
        is_reconstruction_mode,
        normalize_input_mode,
        normalize_reconstruction_mode,
    )

    normalized = normalize_input_mode(str(input_mode)) if input_mode is not None else InputMode.GENERATION
    if not is_reconstruction_mode(normalized):
        return MIN_PARTICIPANTS
    mode = normalize_reconstruction_mode(reconstruction_mode)
    if mode == ReconstructionMode.MULTI_AGENT:
        return MULTI_AGENT_RECONSTRUCTION_MIN_PARTICIPANTS
    return RECONSTRUCTION_MIN_PARTICIPANTS


def build_participant_registry(
    model_ids: list[str],
    *,
    min_participants: int = MIN_PARTICIPANTS,
) -> dict[str, str]:
    if len(model_ids) < min_participants:
        raise ValueError(f"At least {min_participants} models are required")
    registry: dict[str, str] = {}
    used: set[str] = set()
    for model_id in model_ids:
        normalized_id = normalize_model_id(model_id)
        if not normalized_id:
            raise ValueError("Model id cannot be empty")
        base = slug_from_model_id(normalized_id)
        key = base
        suffix = 2
        while key in used:
            key = f"{base}-{suffix}"
            suffix += 1
        used.add(key)
        registry[key] = normalized_id
    return registry


def gate_vote_threshold(reviewer_count: int) -> int:
    return max(1, math.ceil(2 / 3 * reviewer_count))


def find_invalid_model_ids(model_ids: list[str], valid_ids: set[str]) -> list[str]:
    invalid: list[str] = []
    for model_id in model_ids:
        normalized = normalize_model_id(model_id)
        if not normalized or normalized not in valid_ids:
            invalid.append(model_id)
    return invalid
