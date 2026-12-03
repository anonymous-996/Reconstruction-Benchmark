"""Publication date parsing and temporal filtering for HindSight mode."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Literal

ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
YEAR_ONLY_RE = re.compile(r"^(\d{4})$")


def parse_publication_date(published: str | None) -> date | None:
    if not published:
        return None
    text = published.strip()
    match = ISO_DATE_RE.match(text)
    if match:
        year, month, day = (int(match.group(index)) for index in range(1, 4))
        try:
            return date(year, month, day)
        except ValueError:
            return None
    match = YEAR_ONLY_RE.match(text)
    if match:
        return date(int(match.group(1)), 12, 31)
    return None


def publication_timing(
    published: str | None,
    cutoff: date,
) -> Literal["before", "on_or_after", "unknown"]:
    parsed = parse_publication_date(published)
    if parsed is None:
        return "unknown"
    if parsed < cutoff:
        return "before"
    return "on_or_after"


def is_before_cutoff(published: str | None, cutoff: date) -> bool:
    timing = publication_timing(published, cutoff)
    return timing == "before"


def is_on_or_after_cutoff(published: str | None, cutoff: date) -> bool:
    timing = publication_timing(published, cutoff)
    return timing == "on_or_after"


def is_within_window(
    published: str | None,
    *,
    start: date,
    end: date,
) -> bool:
    parsed = parse_publication_date(published)
    if parsed is None:
        return False
    return start <= parsed <= end


def add_months(value: date, months: int) -> date:
    month_index = value.month - 1 + months
    year = value.year + month_index // 12
    month = month_index % 12 + 1
    day = min(value.day, _days_in_month(year, month))
    return date(year, month, day)


def _days_in_month(year: int, month: int) -> int:
    if month == 12:
        next_month = date(year + 1, 1, 1)
    else:
        next_month = date(year, month + 1, 1)
    return (next_month - timedelta(days=1)).day


def parse_cutoff_date(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        raise ValueError("Cutoff date is required for HindSight mode")
    parsed = parse_publication_date(text)
    if parsed is None:
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
        except ValueError as exc:
            raise ValueError(f"Invalid cutoff date: {value}") from exc
    return parsed


def days_between_dates(start: date, end: date) -> int:
    """Inclusive post-T window length when end is ground_truth_window_end(T, days)."""
    delta = (end - start).days
    if delta < 1:
        raise ValueError("Evaluation window end must be after cutoff date T")
    return delta


def ground_truth_window_end_from_end_date(cutoff: date, end: date) -> int:
    return days_between_dates(cutoff, end)
