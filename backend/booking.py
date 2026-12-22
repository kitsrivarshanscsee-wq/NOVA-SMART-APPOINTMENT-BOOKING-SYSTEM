"""Appointment availability, booking, cancellation, and notification stubs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import config
from database.db import (
    AuthorizationError,
    SlotUnavailableError,
    create_appointment_atomic,
    get_all_appointments,
    get_appointment_by_id,
    get_appointment_counts,
    get_booked_appointments_for_day,
    get_service_by_id,
    get_user_appointments,
    get_user_by_id,
    list_all_users,
    update_appointment_status,
)


class BookingError(Exception):
    """Raised when a booking or cancellation request violates business rules."""


class NotificationProvider(Protocol):
    """Interface for outbound email/SMS appointment notifications."""

    channel: str

    def send(self, recipient: str, subject: str, body: str) -> dict[str, str]:
        """Deliver a notification and return a delivery receipt."""


@dataclass
class StubEmailProvider:
    """Stub email provider (no external network or paid API calls)."""

    channel: str = "email"

    def send(self, recipient: str, subject: str, body: str) -> dict[str, str]:
        """Simulate sending an email notification."""
        return {
            "channel": self.channel,
            "status": "stub_sent",
            "recipient": recipient,
            "subject": subject,
        }


@dataclass
class StubSMSProvider:
    """Stub SMS provider (no external network or paid API calls)."""

    channel: str = "sms"

    def send(self, recipient: str, subject: str, body: str) -> dict[str, str]:
        """Simulate sending an SMS notification."""
        return {
            "channel": self.channel,
            "status": "stub_sent",
            "recipient": recipient,
            "subject": subject,
        }


def generate_candidate_slots(
    target_date: date,
    duration_minutes: int,
) -> list[tuple[datetime, datetime]]:
    """Generate all valid slot intervals on target_date within configured business hours.

    Note: Uses naive local datetime objects; production must handle time zones.
    """
    if target_date.weekday() not in config.BUSINESS_WEEKDAYS:
        return []
    if duration_minutes <= 0:
        raise BookingError("Service duration must be positive.")

    day_start = datetime.combine(target_date, config.BUSINESS_START_TIME)
    day_end = datetime.combine(target_date, config.BUSINESS_END_TIME)
    step = timedelta(minutes=config.SLOT_STEP_MINUTES)
    duration = timedelta(minutes=duration_minutes)

    slots: list[tuple[datetime, datetime]] = []
    cursor = day_start
    while cursor + duration <= day_end:
        slots.append((cursor, cursor + duration))
        cursor += step
    return slots


def _intervals_overlap(
    start_a: datetime,
    end_a: datetime,
    start_b: datetime,
    end_b: datetime,
) -> bool:
    return start_a < end_b and end_a > start_b


def get_available_slots(
    target_date: date,
    service_id: int,
    db_path: Path | str | None = None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Return available slots for target_date and service_id with scheduling context."""
    service = get_service_by_id(service_id, db_path=db_path)
    if service is None:
        raise BookingError("Selected service was not found.")

    duration_minutes = int(service["duration_minutes"])
    candidates = generate_candidate_slots(target_date, duration_minutes)
    if not candidates:
        return []

    current_dt = datetime.now() if now is None else now
    booked_rows = get_booked_appointments_for_day(
        target_date.isoformat(),
        db_path=db_path,
    )
    booked_intervals: list[tuple[datetime, datetime]] = [
        (
            datetime.fromisoformat(str(row["start_time"])),
            datetime.fromisoformat(str(row["end_time"])),
        )
        for row in booked_rows
    ]
    bookings_that_day = len(booked_intervals)
    days_until = max(0, (target_date - current_dt.date()).days)

    available: list[dict[str, Any]] = []
    for slot_start, slot_end in candidates:
        if slot_start <= current_dt:
            continue
        if any(
            _intervals_overlap(slot_start, slot_end, b_start, b_end)
            for b_start, b_end in booked_intervals
        ):
            continue

        is_adjacent = int(
            any(
                slot_start == b_end or slot_end == b_start
                for b_start, b_end in booked_intervals
            )
        )
        available.append(
            {
                "service_id": int(service["id"]),
                "service_name": str(service["name"]),
                "duration_minutes": duration_minutes,
                "start_dt": slot_start,
                "end_dt": slot_end,
                "start_time": slot_start.isoformat(),
                "end_time": slot_end.isoformat(),
                "label": f"{slot_start.strftime('%H:%M')} - {slot_end.strftime('%H:%M')}",
                "hour_of_day": slot_start.hour + (slot_start.minute / 60.0),
                "day_of_week": slot_start.weekday(),
                "bookings_that_day": bookings_that_day,
                "days_until": days_until,
                "is_adjacent": is_adjacent,
            }
        )
    return available


def _validate_slot_within_schedule(
    start_dt: datetime,
    duration_minutes: int,
    current_dt: datetime,
) -> datetime:
    """Validate that start_dt aligns with configured business hours and is in the future."""
    if start_dt <= current_dt:
        raise BookingError("Cannot book an appointment in the past.")
    if start_dt.weekday() not in config.BUSINESS_WEEKDAYS:
        raise BookingError("Appointments are only available Monday through Friday.")

    day_start = datetime.combine(start_dt.date(), config.BUSINESS_START_TIME)
    day_end = datetime.combine(start_dt.date(), config.BUSINESS_END_TIME)
    end_dt = start_dt + timedelta(minutes=duration_minutes)

    if start_dt < day_start or end_dt > day_end:
        raise BookingError(
            f"Appointment must fit within business hours "
            f"({config.BUSINESS_START_TIME.strftime('%H:%M')}–"
            f"{config.BUSINESS_END_TIME.strftime('%H:%M')})."
        )

    offset_minutes = int((start_dt - day_start).total_seconds() // 60)
    if (
        start_dt.second != 0
        or start_dt.microsecond != 0
        or offset_minutes % config.SLOT_STEP_MINUTES != 0
    ):
        raise BookingError(
            f"Appointment start time must align with {config.SLOT_STEP_MINUTES}-minute steps."
        )
    return end_dt


def book_appointment(
    user_id: int,
    service_id: int,
    start_dt: datetime,
    db_path: Path | str | None = None,
    email_provider: NotificationProvider | None = None,
    sms_provider: NotificationProvider | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Book an appointment after validating user, service, business hours, and availability."""
    user = get_user_by_id(user_id, db_path=db_path)
    if user is None:
        raise BookingError("User account not found.")

    service = get_service_by_id(service_id, db_path=db_path)
    if service is None:
        raise BookingError("Selected service was not found.")

    current_dt = datetime.now() if now is None else now
    duration_minutes = int(service["duration_minutes"])
    end_dt = _validate_slot_within_schedule(start_dt, duration_minutes, current_dt)

    appointment = create_appointment_atomic(
        user_id=int(user["id"]),
        service_id=int(service["id"]),
        start_dt=start_dt,
        end_dt=end_dt,
        db_path=db_path,
    )

    email = email_provider or StubEmailProvider()
    sms = sms_provider or StubSMSProvider()
    subject = f"NOVA Booking Confirmed: {service['name']}"
    body = (
        f"Your {service['name']} appointment is booked for "
        f"{start_dt.strftime('%Y-%m-%d %H:%M')}."
    )
    appointment["notifications"] = [
        email.send(str(user["email"]), subject, body),
        sms.send("stub-phone", subject, body),
    ]
    return appointment


def cancel_appointment(
    appointment_id: int,
    acting_user_id: int,
    db_path: Path | str | None = None,
    email_provider: NotificationProvider | None = None,
) -> dict[str, Any]:
    """Cancel an appointment if the acting user is the owner or an admin."""
    acting_user = get_user_by_id(acting_user_id, db_path=db_path)
    if acting_user is None:
        raise AuthorizationError("Authenticated user not found.")

    appointment = get_appointment_by_id(appointment_id, db_path=db_path)
    if appointment is None:
        raise BookingError("Appointment not found.")

    is_owner = int(appointment["user_id"]) == int(acting_user["id"])
    is_admin = acting_user["role"] == "admin"
    if not (is_owner or is_admin):
        raise AuthorizationError(
            "You do not have permission to cancel this appointment."
        )

    if appointment["status"] == "cancelled":
        raise BookingError("Appointment is already cancelled.")

    updated = update_appointment_status(
        appointment_id=int(appointment_id),
        new_status="cancelled",
        db_path=db_path,
    )
    assert updated is not None

    email = email_provider or StubEmailProvider()
    updated["notifications"] = [
        email.send(
            str(updated["user_email"]),
            f"NOVA Booking Cancelled: {updated['service_name']}",
            f"Your appointment at {updated['start_time']} has been cancelled.",
        )
    ]
    return updated


def get_user_dashboard_appointments(
    user_id: int,
    db_path: Path | str | None = None,
    now: datetime | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return a user's appointments split into upcoming, past, and cancelled lists."""
    current_dt = datetime.now() if now is None else now
    rows = get_user_appointments(user_id, db_path=db_path)

    upcoming: list[dict[str, Any]] = []
    past: list[dict[str, Any]] = []
    cancelled: list[dict[str, Any]] = []

    for row in rows:
        start_dt = datetime.fromisoformat(str(row["start_time"]))
        if row["status"] == "cancelled":
            cancelled.append(row)
        elif start_dt >= current_dt:
            upcoming.append(row)
        else:
            past.append(row)

    upcoming.sort(key=lambda item: item["start_time"])
    return {
        "upcoming": upcoming,
        "past": past,
        "cancelled": cancelled,
        "all": rows,
    }


def admin_list_users(
    acting_user_id: int,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Admin-only: list all registered users."""
    return list_all_users(acting_user_id, db_path=db_path)


def admin_list_appointments(
    acting_user_id: int,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Admin-only: list all appointments across users."""
    return get_all_appointments(acting_user_id, db_path=db_path)


def admin_get_counts(
    acting_user_id: int,
    db_path: Path | str | None = None,
) -> dict[str, dict[str, int]]:
    """Admin-only: return counts grouped by status and by service."""
    return get_appointment_counts(acting_user_id, db_path=db_path)
