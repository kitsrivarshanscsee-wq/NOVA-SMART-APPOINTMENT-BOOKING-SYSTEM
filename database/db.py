"""SQLite connection management, initialization, seeding, and persistence functions."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import config
from backend.security import (
    ValidationError,
    hash_password,
    normalize_email,
    validate_email,
    validate_name,
    validate_password_strength,
    verify_password,
)


class DatabaseError(Exception):
    """Base exception for database errors."""


class DuplicateEmailError(DatabaseError):
    """Raised when attempting to register an already existing email."""


class AuthorizationError(PermissionError):
    """Raised when a non-admin user invokes an admin-only operation."""


class SlotUnavailableError(DatabaseError):
    """Raised when a requested appointment slot is already booked or overlaps."""


def _resolve_db_path(db_path: Path | str | None = None) -> Path:
    return Path(db_path) if db_path is not None else config.DEFAULT_DB_PATH


def _now_iso() -> str:
    """Return local current timestamp in ISO 8601 format (seconds precision).

    Note: Production systems must store UTC and handle explicit time zones.
    """
    return datetime.now().replace(microsecond=0).isoformat()


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and Row factory set."""
    resolved = _resolve_db_path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def transaction(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager providing an explicit IMMEDIATE transaction."""
    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        yield conn
        conn.execute("COMMIT;")
    except Exception:
        try:
            conn.execute("ROLLBACK;")
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.close()


def _row_to_public_user(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "id": int(row["id"]),
        "name": str(row["name"]),
        "email": str(row["email"]),
        "role": str(row["role"]),
        "created_at": str(row["created_at"]),
    }


def init_db(db_path: Path | str | None = None) -> Path:
    """Initialize schema, seed services, and idempotently seed the demo admin."""
    resolved = _resolve_db_path(db_path)
    schema_sql = config.SCHEMA_PATH.read_text(encoding="utf-8")

    conn = get_connection(resolved)
    try:
        conn.executescript(schema_sql)
        conn.execute("PRAGMA foreign_keys = ON;")

        conn.execute("BEGIN IMMEDIATE;")
        try:
            for service_name, duration_minutes in config.DEFAULT_SERVICES:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO services (name, duration_minutes)
                    VALUES (?, ?);
                    """,
                    (service_name, int(duration_minutes)),
                )

            admin_email = normalize_email(config.DEFAULT_ADMIN_EMAIL)
            existing_admin = conn.execute(
                "SELECT id FROM users WHERE email = ?;",
                (admin_email,),
            ).fetchone()
            if existing_admin is None:
                password_hash, salt = hash_password(config.DEFAULT_ADMIN_PASSWORD)
                conn.execute(
                    """
                    INSERT INTO users (name, email, password_hash, salt, role, created_at)
                    VALUES (?, ?, ?, ?, 'admin', ?);
                    """,
                    (
                        config.DEFAULT_ADMIN_NAME,
                        admin_email,
                        password_hash,
                        salt,
                        _now_iso(),
                    ),
                )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
    finally:
        conn.close()

    return resolved


def is_default_admin_password_active(db_path: Path | str | None = None) -> bool:
    """Return True if the seeded demo admin account still uses the demo password."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT password_hash, salt FROM users WHERE email = ?;",
            (normalize_email(config.DEFAULT_ADMIN_EMAIL),),
        ).fetchone()
        if row is None:
            return False
        return verify_password(
            config.DEMO_ADMIN_PASSWORD_LITERAL,
            str(row["password_hash"]),
            str(row["salt"]),
        )
    finally:
        conn.close()


def create_user(
    name: str,
    email: str,
    password: str,
    role: str = "user",
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate inputs, hash password with PBKDF2, and persist a new user."""
    cleaned_name = validate_name(name)
    normalized_email = validate_email(email)
    validate_password_strength(password)
    if role not in ("user", "admin"):
        raise ValidationError("Invalid user role.")

    password_hash, salt = hash_password(password)
    created_at = _now_iso()

    with transaction(db_path) as conn:
        try:
            cursor = conn.execute(
                """
                INSERT INTO users (name, email, password_hash, salt, role, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (cleaned_name, normalized_email, password_hash, salt, role, created_at),
            )
        except sqlite3.IntegrityError as exc:
            raise DuplicateEmailError(
                "An account with this email address already exists."
            ) from exc

        user_id = int(cursor.lastrowid)
        row = conn.execute(
            "SELECT id, name, email, role, created_at FROM users WHERE id = ?;",
            (user_id,),
        ).fetchone()
        user = _row_to_public_user(row)
        assert user is not None
        return user


def authenticate_user(
    email: str,
    password: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Verify credentials and return the public user dict, or None on failure."""
    if not isinstance(email, str) or not isinstance(password, str):
        return None
    normalized_email = normalize_email(email)
    if not normalized_email or not password:
        return None

    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT id, name, email, password_hash, salt, role, created_at
            FROM users
            WHERE email = ?;
            """,
            (normalized_email,),
        ).fetchone()
        if row is None:
            return None
        if not verify_password(password, str(row["password_hash"]), str(row["salt"])):
            return None
        return _row_to_public_user(row)
    finally:
        conn.close()


def get_user_by_id(
    user_id: int,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Fetch a user by primary key without returning password hash or salt."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT id, name, email, role, created_at FROM users WHERE id = ?;",
            (int(user_id),),
        ).fetchone()
        return _row_to_public_user(row)
    finally:
        conn.close()


def require_admin(acting_user_id: int, db_path: Path | str | None = None) -> dict[str, Any]:
    """Verify that acting_user_id belongs to an existing admin user."""
    user = get_user_by_id(acting_user_id, db_path=db_path)
    if user is None or user["role"] != "admin":
        raise AuthorizationError("Administrator privileges are required.")
    return user


def list_all_users(
    acting_user_id: int,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return all users (admin-only)."""
    require_admin(acting_user_id, db_path=db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, name, email, role, created_at FROM users ORDER BY id ASC;"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def list_services(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return all available services ordered by id."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, name, duration_minutes FROM services ORDER BY id ASC;"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_service_by_id(
    service_id: int,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Fetch a service by ID."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT id, name, duration_minutes FROM services WHERE id = ?;",
            (int(service_id),),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def get_service_by_name(
    name: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Fetch a service by case-insensitive name."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT id, name, duration_minutes FROM services WHERE LOWER(name) = LOWER(?);",
            (name.strip(),),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def get_booked_appointments_for_day(
    date_prefix: str,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return all active ('booked') appointments whose start_time begins with YYYY-MM-DD."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT a.id, a.user_id, a.service_id, s.name AS service_name,
                   s.duration_minutes, a.start_time, a.end_time, a.status, a.created_at
            FROM appointments a
            JOIN services s ON s.id = a.service_id
            WHERE a.status = 'booked' AND a.start_time LIKE ?
            ORDER BY a.start_time ASC;
            """,
            (f"{date_prefix}%",),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def create_appointment_atomic(
    user_id: int,
    service_id: int,
    start_dt: datetime,
    end_dt: datetime,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Insert a new booked appointment after an in-transaction overlap check."""
    start_iso = start_dt.replace(microsecond=0).isoformat()
    end_iso = end_dt.replace(microsecond=0).isoformat()
    day_prefix = start_dt.date().isoformat()
    created_at = _now_iso()

    with transaction(db_path) as conn:
        # Application-level overlap check inside IMMEDIATE transaction
        existing_rows = conn.execute(
            """
            SELECT id, start_time, end_time
            FROM appointments
            WHERE status = 'booked' AND start_time LIKE ?;
            """,
            (f"{day_prefix}%",),
        ).fetchall()

        for row in existing_rows:
            existing_start = datetime.fromisoformat(str(row["start_time"]))
            existing_end = datetime.fromisoformat(str(row["end_time"]))
            if existing_start < end_dt and existing_end > start_dt:
                raise SlotUnavailableError(
                    "Selected time overlaps with an existing booked appointment."
                )

        try:
            cursor = conn.execute(
                """
                INSERT INTO appointments (user_id, service_id, start_time, end_time, status, created_at)
                VALUES (?, ?, ?, ?, 'booked', ?);
                """,
                (int(user_id), int(service_id), start_iso, end_iso, created_at),
            )
        except sqlite3.IntegrityError as exc:
            raise SlotUnavailableError(
                "This time slot has already been booked."
            ) from exc

        appt_id = int(cursor.lastrowid)
        created = conn.execute(
            """
            SELECT a.id, a.user_id, u.name AS user_name, u.email AS user_email,
                   a.service_id, s.name AS service_name, s.duration_minutes,
                   a.start_time, a.end_time, a.status, a.created_at
            FROM appointments a
            JOIN users u ON u.id = a.user_id
            JOIN services s ON s.id = a.service_id
            WHERE a.id = ?;
            """,
            (appt_id,),
        ).fetchone()
        assert created is not None
        return dict(created)


def get_appointment_by_id(
    appointment_id: int,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Fetch a single appointment joined with user and service metadata."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT a.id, a.user_id, u.name AS user_name, u.email AS user_email,
                   a.service_id, s.name AS service_name, s.duration_minutes,
                   a.start_time, a.end_time, a.status, a.created_at
            FROM appointments a
            JOIN users u ON u.id = a.user_id
            JOIN services s ON s.id = a.service_id
            WHERE a.id = ?;
            """,
            (int(appointment_id),),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def get_user_appointments(
    user_id: int,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return all appointments belonging to a specific user ordered by start_time."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT a.id, a.user_id, a.service_id, s.name AS service_name,
                   s.duration_minutes, a.start_time, a.end_time, a.status, a.created_at
            FROM appointments a
            JOIN services s ON s.id = a.service_id
            WHERE a.user_id = ?
            ORDER BY a.start_time DESC;
            """,
            (int(user_id),),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def update_appointment_status(
    appointment_id: int,
    new_status: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Update an appointment's status and return the updated record."""
    if new_status not in ("booked", "cancelled"):
        raise ValidationError("Status must be 'booked' or 'cancelled'.")
    with transaction(db_path) as conn:
        conn.execute(
            "UPDATE appointments SET status = ? WHERE id = ?;",
            (new_status, int(appointment_id)),
        )
        row = conn.execute(
            """
            SELECT a.id, a.user_id, u.name AS user_name, u.email AS user_email,
                   a.service_id, s.name AS service_name, s.duration_minutes,
                   a.start_time, a.end_time, a.status, a.created_at
            FROM appointments a
            JOIN users u ON u.id = a.user_id
            JOIN services s ON s.id = a.service_id
            WHERE a.id = ?;
            """,
            (int(appointment_id),),
        ).fetchone()
        return dict(row) if row is not None else None


def get_all_appointments(
    acting_user_id: int,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return all appointments across all users (admin-only)."""
    require_admin(acting_user_id, db_path=db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT a.id, a.user_id, u.name AS user_name, u.email AS user_email,
                   a.service_id, s.name AS service_name, s.duration_minutes,
                   a.start_time, a.end_time, a.status, a.created_at
            FROM appointments a
            JOIN users u ON u.id = a.user_id
            JOIN services s ON s.id = a.service_id
            ORDER BY a.start_time DESC;
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_appointment_counts(
    acting_user_id: int,
    db_path: Path | str | None = None,
) -> dict[str, dict[str, int]]:
    """Return appointment counts grouped by status and by service (admin-only)."""
    require_admin(acting_user_id, db_path=db_path)
    conn = get_connection(db_path)
    try:
        status_rows = conn.execute(
            "SELECT status, COUNT(*) AS total FROM appointments GROUP BY status;"
        ).fetchall()
        service_rows = conn.execute(
            """
            SELECT s.name AS service_name, COUNT(a.id) AS total
            FROM services s
            LEFT JOIN appointments a ON a.service_id = s.id
            GROUP BY s.id, s.name
            ORDER BY s.id ASC;
            """
        ).fetchall()
        return {
            "by_status": {str(r["status"]): int(r["total"]) for r in status_rows},
            "by_service": {
                str(r["service_name"]): int(r["total"]) for r in service_rows
            },
        }
    finally:
        conn.close()
