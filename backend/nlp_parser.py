"""Regex and datetime-based extraction for dates, times, and services."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

WEEKDAY_MAP: dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_TODAY_RE = re.compile(r"\btoday\b", re.IGNORECASE)
_TOMORROW_RE = re.compile(r"\btomorrow\b", re.IGNORECASE)
_WEEKDAY_RE = re.compile(
    r"\b(?:(next)\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)

# 12-hour format with required am/pm (e.g., 3pm, 3:30 pm, 12:15am)
_TIME_12H_RE = re.compile(
    r"(?<![\d:])(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*(am|pm)\b",
    re.IGNORECASE,
)
# 24-hour format HH:MM (e.g., 15:00, 09:30)
_TIME_24H_RE = re.compile(
    r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])",
)

_SERVICE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Checkup", re.compile(r"\bcheck[\s-]?up\b", re.IGNORECASE)),
    ("Follow-up", re.compile(r"\bfollow[\s-]?up\b", re.IGNORECASE)),
    ("Consultation", re.compile(r"\bconsultation\b|\bconsult\b", re.IGNORECASE)),
)


@dataclass(frozen=True)
class ParsedEntities:
    """Extracted scheduling entities from free-text user input."""

    target_date: date | None
    target_time: time | None
    service_name: str | None


def parse_date(text: str, reference_dt: datetime | None = None) -> date | None:
    """Extract a date from free text. Returns None if no valid date is found."""
    if not isinstance(text, str) or not text.strip():
        return None

    ref_date = (datetime.now() if reference_dt is None else reference_dt).date()

    try:
        iso_match = _ISO_DATE_RE.search(text)
        if iso_match:
            year, month, day = (int(iso_match.group(i)) for i in (1, 2, 3))
            return date(year, month, day)

        if _TODAY_RE.search(text):
            return ref_date

        if _TOMORROW_RE.search(text):
            return ref_date + timedelta(days=1)

        weekday_match = _WEEKDAY_RE.search(text)
        if weekday_match:
            weekday_name = weekday_match.group(2).lower()
            target_wd = WEEKDAY_MAP[weekday_name]
            days_ahead = (target_wd - ref_date.weekday()) % 7
            if days_ahead == 0:
                days_ahead = 7
            return ref_date + timedelta(days=days_ahead)
    except (ValueError, KeyError, OverflowError):
        return None

    return None


def parse_time(text: str) -> time | None:
    """Extract a time from free text (12h am/pm or 24h HH:MM). Returns None if not found."""
    if not isinstance(text, str) or not text.strip():
        return None

    try:
        match_12 = _TIME_12H_RE.search(text)
        if match_12:
            hour = int(match_12.group(1))
            minute = int(match_12.group(2)) if match_12.group(2) is not None else 0
            meridiem = match_12.group(3).lower()
            if meridiem == "am":
                hour = 0 if hour == 12 else hour
            else:
                hour = 12 if hour == 12 else hour + 12
            return time(hour, minute)

        match_24 = _TIME_24H_RE.search(text)
        if match_24:
            hour = int(match_24.group(1))
            minute = int(match_24.group(2))
            return time(hour, minute)
    except ValueError:
        return None

    return None


def parse_service(text: str) -> str | None:
    """Extract a known NOVA service name from free text, or return None."""
    if not isinstance(text, str) or not text.strip():
        return None
    for canonical_name, pattern in _SERVICE_PATTERNS:
        if pattern.search(text):
            return canonical_name
    return None


def parse_booking_text(
    text: str,
    reference_dt: datetime | None = None,
) -> ParsedEntities:
    """Extract date, time, and service name safely without raising on bad input."""
    return ParsedEntities(
        target_date=parse_date(text, reference_dt=reference_dt),
        target_time=parse_time(text),
        service_name=parse_service(text),
    )
