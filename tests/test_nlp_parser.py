"""Tests for regex and datetime-based NLP parser."""

from __future__ import annotations

from datetime import date, datetime, time

from backend.nlp_parser import parse_booking_text, parse_date, parse_service, parse_time


# Reference: Thursday 2026-12-17
REF_DT = datetime(2026, 12, 17, 9, 0)


def test_parse_relative_and_iso_dates() -> None:
    """Parser supports today, tomorrow, weekdays with optional next, and ISO dates."""
    assert parse_date("Book me for today", reference_dt=REF_DT) == date(2026, 12, 17)
    assert parse_date("Tomorrow works", reference_dt=REF_DT) == date(2026, 12, 18)
    assert parse_date("next Tuesday please", reference_dt=REF_DT) == date(2026, 12, 22)
    assert parse_date("on Monday", reference_dt=REF_DT) == date(2026, 12, 21)
    assert parse_date("2026-12-25 at 10:00", reference_dt=REF_DT) == date(2026, 12, 25)


def test_parse_supported_times() -> None:
    """Parser supports 12-hour am/pm and 24-hour HH:MM formats."""
    assert parse_time("at 3pm") == time(15, 0)
    assert parse_time("around 3:30 pm") == time(15, 30)
    assert parse_time("at 9 am") == time(9, 0)
    assert parse_time("at 15:00") == time(15, 0)
    assert parse_time("12:00 pm") == time(12, 0)
    assert parse_time("09:30") == time(9, 30)


def test_parse_full_sentence_and_service() -> None:
    """Combined parser extracts date, time, and service accurately."""
    parsed = parse_booking_text(
        "Book a checkup next Tuesday at 3pm",
        reference_dt=REF_DT,
    )
    assert parsed.target_date == date(2026, 12, 22)
    assert parsed.target_time == time(15, 0)
    assert parsed.service_name == "Checkup"
    assert parse_service("Need a follow-up") == "Follow-up"
    assert parse_service("consultation tomorrow") == "Consultation"


def test_parser_failure_cases_return_none_without_raising() -> None:
    """Bad, missing, or invalid inputs return None and never raise."""
    # Failure 1: empty / garbage input
    empty = parse_booking_text("", reference_dt=REF_DT)
    assert empty.target_date is None
    assert empty.target_time is None
    assert empty.service_name is None

    # Failure 2: invalid calendar date (Feb 30)
    assert parse_date("Book for 2026-02-30", reference_dt=REF_DT) is None

    # Failure 3: invalid times (25:00, 13pm, 3:75 pm)
    assert parse_time("at 25:00") is None
    assert parse_time("at 13pm") is None
    assert parse_time("at 3:75 pm") is None

    # Failure 4: non-string input should safely return None
    assert parse_date(None) is None  # type: ignore[arg-type]
    assert parse_time(None) is None  # type: ignore[arg-type]
