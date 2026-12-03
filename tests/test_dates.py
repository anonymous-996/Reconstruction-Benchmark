"""Tests for publication date parsing and temporal filters."""

from datetime import date

from ai_professor.search.dates import (
    add_months,
    days_between_dates,
    is_before_cutoff,
    is_on_or_after_cutoff,
    is_within_window,
    parse_cutoff_date,
    parse_publication_date,
)


def test_parse_publication_date_iso() -> None:
    assert parse_publication_date("2023-06-01") == date(2023, 6, 1)


def test_parse_publication_date_flexible_month_day() -> None:
    assert parse_publication_date("2026-2-24") == date(2026, 2, 24)


def test_parse_cutoff_date_accepts_crossref_style_date() -> None:
    assert parse_cutoff_date("2026-2-24") == date(2026, 2, 24)


def test_parse_publication_date_year_only_uses_year_end() -> None:
    assert parse_publication_date("2022") == date(2022, 12, 31)


def test_is_before_cutoff() -> None:
    cutoff = date(2023, 6, 1)
    assert is_before_cutoff("2023-05-31", cutoff) is True
    assert is_before_cutoff("2023-06-01", cutoff) is False
    assert is_before_cutoff("2022", cutoff) is True


def test_is_on_or_after_cutoff() -> None:
    cutoff = date(2023, 6, 1)
    assert is_on_or_after_cutoff("2023-06-01", cutoff) is True
    assert is_on_or_after_cutoff("2023-05-31", cutoff) is False


def test_is_within_window() -> None:
    start = date(2023, 6, 1)
    end = date(2024, 12, 31)
    assert is_within_window("2023-06-01", start=start, end=end) is True
    assert is_within_window("2025", start=start, end=end) is False
    assert is_within_window("2023-05-31", start=start, end=end) is False


def test_add_months() -> None:
    assert add_months(date(2023, 6, 1), 30) == date(2025, 12, 1)


def test_parse_cutoff_date() -> None:
    assert parse_cutoff_date("2023-06-01") == date(2023, 6, 1)


def test_days_between_dates() -> None:
    assert days_between_dates(date(2023, 6, 1), date(2023, 7, 1)) == 30
    assert days_between_dates(date(2026, 5, 28), date(2026, 6, 27)) == 30
