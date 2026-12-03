"""Tests for HindSight cutoff vs model release dates."""

from datetime import date

from ai_professor.models.model_release import (
    earliest_allowed_hindsight_cutoff,
    is_hindsight_cutoff_allowed,
    model_release_date,
)


def test_model_release_date_prefers_openrouter_created() -> None:
    release = model_release_date("vendor/model", created=1_704_067_200)  # 2024-01-01 UTC
    assert release == date(2024, 1, 1)


def test_earliest_allowed_cutoff_is_day_after_latest_release() -> None:
    earliest = earliest_allowed_hindsight_cutoff(
        ["a/model", "b/model"],
        created_by_id={
            "a/model": 1_704_067_200,
            "b/model": 1_735_689_600,  # 2025-01-01 UTC
        },
    )
    assert earliest == date(2025, 1, 2)


def test_cutoff_on_release_day_is_rejected() -> None:
    created_by_id = {"a/model": 1_735_689_600}
    assert is_hindsight_cutoff_allowed(date(2025, 1, 1), ["a/model"], created_by_id=created_by_id) is False
    assert is_hindsight_cutoff_allowed(date(2025, 1, 2), ["a/model"], created_by_id=created_by_id) is True
