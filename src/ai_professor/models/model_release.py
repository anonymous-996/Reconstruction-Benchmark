"""Model release dates for HindSight cutoff validation."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

# Fallback when OpenRouter does not expose `created` for a model id.
KNOWN_MODEL_RELEASE_DATES: dict[str, str] = {
    "deepseek/deepseek-v4-pro": "2026-04-24",
    "deepseek/deepseek-v4-flash-0731": "2026-07-31",
    "anthropic/claude-opus-4.8": "2026-05-27",
    "z-ai/glm-5.2": "2026-06-16",
    "qwen/qwen3.7-max": "2026-05-21",
    "qwen/qwen3.8-max": "2026-06-01",
    "openai/gpt-5.6-sol-pro": "2026-07-09",
    "google/gemini-3.5-flash": "2026-05-19",
    # Kept for older checkpoints / configs.
    "google/gemini-3.1-pro-preview": "2025-05-01",
    "openai/gpt-5.5": "2025-06-01",
}


def release_date_from_timestamp(created: int | float | None) -> date | None:
    if created is None:
        return None
    try:
        return datetime.fromtimestamp(float(created), tz=timezone.utc).date()
    except (OSError, OverflowError, ValueError):
        return None


def model_release_date(model_id: str, *, created: int | float | None = None) -> date | None:
    parsed = release_date_from_timestamp(created)
    if parsed is not None:
        return parsed
    known = KNOWN_MODEL_RELEASE_DATES.get(model_id.strip())
    if known:
        return date.fromisoformat(known)
    return None


def latest_model_release_date(
    model_ids: list[str],
    *,
    created_by_id: dict[str, int | float | None] | None = None,
) -> date | None:
    created_by_id = created_by_id or {}
    release_dates = [
        model_release_date(model_id, created=created_by_id.get(model_id))
        for model_id in model_ids
    ]
    known = [item for item in release_dates if item is not None]
    if not known:
        return None
    return max(known)


def earliest_allowed_hindsight_cutoff(
    model_ids: list[str],
    *,
    created_by_id: dict[str, int | float | None] | None = None,
) -> date | None:
    latest_release = latest_model_release_date(model_ids, created_by_id=created_by_id)
    if latest_release is None:
        return None
    return latest_release + timedelta(days=1)


def is_hindsight_cutoff_allowed(
    cutoff: date,
    model_ids: list[str],
    *,
    created_by_id: dict[str, int | float | None] | None = None,
) -> bool:
    earliest = earliest_allowed_hindsight_cutoff(model_ids, created_by_id=created_by_id)
    if earliest is None:
        return True
    return cutoff >= earliest
