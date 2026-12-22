"""Tests for appointment availability, booking, double-booking prevention, and admin access."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime
from pathlib import Path

import pytest

import config
from backend.booking import (
    BookingError,
    admin_get_counts,
    admin_list_appointments,
    book_appointment,
    cancel_appointment,
    generate_candidate_slots,
    get_available_slots,
    get_user_dashboard_appointments,
)
from database.db import (
    AuthorizationError,
    SlotUnavailableError,
    authenticate_user,
    create_user,
    get_connection,
    get_service_by_name,
    init_db,
)


def _setup_db(tmp_path: Path) -> tuple[Path, dict, dict, dict]:
    db_file = tmp_path / "booking_test.db"
    init_db(db_file)
    admin = authenticate_user(
        config.DEFAULT_ADMIN_EMAIL,
        config.DEFAULT_ADMIN_PASSWORD,
        db_path=db_file,
    )
    assert admin is not None
    alice = create_user("Alice", "alice@example.com", "AlicePass1!", db_path=db_file)
    bob = create_user("Bob", "bob@example.com", "BobPass1!", db_path=db_file)
    return db_file, admin, alice, bob


def test_candidate_slots_respect_business_hours_and_weekdays() -> None:
    """Slots are generated Mon-Fri 09:00-17:00 and empty on weekends."""
    # Monday 2026-12-21
    monday_slots = generate_candidate_slots(date(2026, 12, 21), duration_minutes=30)
    assert len(monday_slots) == 16
    assert monday_slots[0][0].strftime("%H:%M") == "09:00"
    assert monday_slots[-1][1].strftime("%H:%M") == "17:00"

    # Checkup (45 min) cannot start at 16:30 because 16:30 + 45 > 17:00
    checkup_slots = generate_candidate_slots(date(2026, 12, 21), duration_minutes=45)
    assert checkup_slots[-1][0].strftime("%H:%M") == "16:00"

    # Saturday 2026-12-19
    assert generate_candidate_slots(date(2026, 12, 19), duration_minutes=30) == []


def test_booking_and_double_booking_prevention(tmp_path: Path) -> None:
    """Booking works, prevents exact & overlapping double-bookings, and allows rebooking after cancel."""
    db_file, _, alice, bob = _setup_db(tmp_path)
    consultation = get_service_by_name("Consultation", db_path=db_file)
    checkup = get_service_by_name("Checkup", db_path=db_file)
    assert consultation is not None and checkup is not None

    ref_now = datetime(2026, 12, 17, 9, 0)
    target_start = datetime(2026, 12, 21, 10, 0)

    booked = book_appointment(
        user_id=alice["id"],
        service_id=consultation["id"],
        start_dt=target_start,
        db_path=db_file,
        now=ref_now,
    )
    assert booked["status"] == "booked"
    assert len(booked["notifications"]) == 2

    # Exact duplicate slot rejected
    with pytest.raises(SlotUnavailableError):
        book_appointment(
            user_id=bob["id"],
            service_id=consultation["id"],
            start_dt=target_start,
            db_path=db_file,
            now=ref_now,
        )

    # Overlapping slot (Checkup 09:30 - 10:15 overlaps 10:00 - 10:30) rejected
    with pytest.raises(SlotUnavailableError):
        book_appointment(
            user_id=bob["id"],
            service_id=checkup["id"],
            start_dt=datetime(2026, 12, 21, 9, 30),
            db_path=db_file,
            now=ref_now,
        )

    # Available slots should exclude 10:00 for Consultation
    avail = get_available_slots(
        date(2026, 12, 21),
        consultation["id"],
        db_path=db_file,
        now=ref_now,
    )
    assert all(slot["start_dt"] != target_start for slot in avail)

    # Also verify SQLite partial unique index enforces uniqueness directly
    conn = get_connection(db_file)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO appointments (user_id, service_id, start_time, end_time, status, created_at)
                VALUES (?, ?, ?, ?, 'booked', ?);
                """,
                (
                    bob["id"],
                    consultation["id"],
                    target_start.isoformat(),
                    datetime(2026, 12, 21, 10, 30).isoformat(),
                    ref_now.isoformat(),
                ),
            )
    finally:
        conn.close()


def test_cancellation_by_owner_and_admin_and_non_owner_blocked(tmp_path: Path) -> None:
    """Owner and admin can cancel; unrelated non-admin user is blocked."""
    db_file, admin, alice, bob = _setup_db(tmp_path)
    consultation = get_service_by_name("Consultation", db_path=db_file)
    assert consultation is not None

    ref_now = datetime(2026, 12, 17, 9, 0)
    appt_1 = book_appointment(
        alice["id"],
        consultation["id"],
        datetime(2026, 12, 21, 11, 0),
        db_path=db_file,
        now=ref_now,
    )
    appt_2 = book_appointment(
        alice["id"],
        consultation["id"],
        datetime(2026, 12, 21, 14, 0),
        db_path=db_file,
        now=ref_now,
    )

    # Bob cannot cancel Alice's appointment
    with pytest.raises(AuthorizationError):
        cancel_appointment(appt_1["id"], acting_user_id=bob["id"], db_path=db_file)

    # Owner can cancel
    cancelled_1 = cancel_appointment(
        appt_1["id"],
        acting_user_id=alice["id"],
        db_path=db_file,
    )
    assert cancelled_1["status"] == "cancelled"

    # Re-cancelling fails cleanly
    with pytest.raises(BookingError):
        cancel_appointment(appt_1["id"], acting_user_id=alice["id"], db_path=db_file)

    # Admin can cancel any appointment
    cancelled_2 = cancel_appointment(
        appt_2["id"],
        acting_user_id=admin["id"],
        db_path=db_file,
    )
    assert cancelled_2["status"] == "cancelled"

    # Re-booking a previously cancelled slot succeeds (partial unique index only applies to booked)
    rebooked = book_appointment(
        bob["id"],
        consultation["id"],
        datetime(2026, 12, 21, 11, 0),
        db_path=db_file,
        now=ref_now,
    )
    assert rebooked["status"] == "booked"


def test_dashboard_and_admin_backend_enforcement(tmp_path: Path) -> None:
    """Dashboard categorizes appointments and admin backend rejects non-admins."""
    db_file, admin, alice, _ = _setup_db(tmp_path)
    follow_up = get_service_by_name("Follow-up", db_path=db_file)
    assert follow_up is not None

    ref_now = datetime(2026, 12, 17, 9, 0)
    book_appointment(
        alice["id"],
        follow_up["id"],
        datetime(2026, 12, 22, 9, 30),
        db_path=db_file,
        now=ref_now,
    )

    dash = get_user_dashboard_appointments(alice["id"], db_path=db_file, now=ref_now)
    assert len(dash["upcoming"]) == 1
    assert len(dash["past"]) == 0

    with pytest.raises(AuthorizationError):
        admin_list_appointments(alice["id"], db_path=db_file)
    with pytest.raises(AuthorizationError):
        admin_get_counts(alice["id"], db_path=db_file)

    all_appts = admin_list_appointments(admin["id"], db_path=db_file)
    counts = admin_get_counts(admin["id"], db_path=db_file)
    assert len(all_appts) == 1
    assert counts["by_status"]["booked"] == 1
    assert counts["by_service"]["Follow-up"] == 1
