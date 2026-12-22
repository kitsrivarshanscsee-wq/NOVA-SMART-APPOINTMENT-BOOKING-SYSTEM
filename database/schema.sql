-- NOVA Smart Appointment Booking Assistant SQLite Schema
-- Educational prototype only. Times are stored as ISO 8601 strings in local time;
-- production systems must handle explicit time zones (e.g. UTC + IANA zones).

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user', 'admin')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS services (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    duration_minutes INTEGER NOT NULL CHECK(duration_minutes > 0)
);

CREATE TABLE IF NOT EXISTS appointments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    service_id INTEGER NOT NULL REFERENCES services(id),
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('booked', 'cancelled')),
    created_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS uniq_active_start
    ON appointments(start_time)
    WHERE status = 'booked';
