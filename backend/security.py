"""Security utilities: PBKDF2 hashing, input validation, and session rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import MutableMapping

import config

_EMAIL_RE = re.compile(r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$")
_WEAK_PASSWORDS: frozenset[str] = frozenset(
    {
        "password",
        "password1",
        "password123",
        "12345678",
        "123456789",
        "1234567890",
        "qwerty123",
        "admin123",
        "letmein1",
        "welcome1",
        "changeme",
        "iloveyou",
        "novademo",
    }
)


class ValidationError(ValueError):
    """Raised when user-supplied input fails validation."""


def normalize_email(email: str) -> str:
    """Normalize an email address by trimming whitespace and lowercasing."""
    if not isinstance(email, str):
        raise ValidationError("Email must be a text string.")
    return email.strip().lower()


def validate_email(email: str) -> str:
    """Validate and return a normalized email address."""
    normalized = normalize_email(email)
    if not normalized:
        raise ValidationError("Email address is required.")
    if len(normalized) > config.MAX_EMAIL_LENGTH:
        raise ValidationError(
            f"Email address must be at most {config.MAX_EMAIL_LENGTH} characters."
        )
    if not _EMAIL_RE.match(normalized):
        raise ValidationError("Please enter a valid email address.")
    return normalized


def validate_name(name: str) -> str:
    """Validate and sanitize a user display name."""
    if not isinstance(name, str):
        raise ValidationError("Name must be a text string.")
    cleaned = name.strip()
    if not cleaned:
        raise ValidationError("Name is required.")
    if len(cleaned) > config.MAX_NAME_LENGTH:
        raise ValidationError(
            f"Name must be at most {config.MAX_NAME_LENGTH} characters."
        )
    if any(ord(ch) < 32 for ch in cleaned):
        raise ValidationError("Name contains invalid control characters.")
    return cleaned


def validate_text_length(text: str, max_length: int, field_name: str = "Input") -> str:
    """Validate a generic text field against emptiness and maximum length."""
    if not isinstance(text, str):
        raise ValidationError(f"{field_name} must be a text string.")
    cleaned = text.strip()
    if not cleaned:
        raise ValidationError(f"{field_name} cannot be empty.")
    if len(cleaned) > max_length:
        raise ValidationError(
            f"{field_name} must be at most {max_length} characters."
        )
    return cleaned


def validate_password_strength(password: str) -> None:
    """Ensure password meets minimum length and basic strength rules."""
    if not isinstance(password, str):
        raise ValidationError("Password must be a text string.")
    if len(password) < config.MIN_PASSWORD_LENGTH:
        raise ValidationError(
            f"Password must be at least {config.MIN_PASSWORD_LENGTH} characters long."
        )
    if len(password) > config.MAX_PASSWORD_LENGTH:
        raise ValidationError(
            f"Password must be at most {config.MAX_PASSWORD_LENGTH} characters long."
        )
    if password.strip() != password and not password.strip():
        raise ValidationError("Password cannot be only whitespace.")
    if password.lower() in _WEAK_PASSWORDS:
        raise ValidationError(
            "Password is too common. Choose a stronger password."
        )
    if len(set(password)) < 3:
        raise ValidationError(
            "Password is too repetitive. Use a mix of characters."
        )

    has_alpha = any(ch.isalpha() for ch in password)
    has_digit_or_symbol = any(not ch.isalpha() for ch in password)
    if not (has_alpha and has_digit_or_symbol):
        raise ValidationError(
            "Password must include both letters and at least one number or symbol."
        )


def hash_password(
    password: str,
    salt_hex: str | None = None,
    iterations: int = config.PBKDF2_ITERATIONS,
) -> tuple[str, str]:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random per-user salt.

    Returns (password_hash_hex, salt_hex).
    """
    if iterations < config.PBKDF2_ITERATIONS:
        raise ValueError(
            f"Iteration count must be at least {config.PBKDF2_ITERATIONS}."
        )
    if salt_hex is None:
        salt_bytes = secrets.token_bytes(config.SALT_BYTES)
        salt_hex = salt_bytes.hex()
    else:
        salt_bytes = bytes.fromhex(salt_hex)
        if len(salt_bytes) < config.SALT_BYTES:
            raise ValueError(f"Salt must be at least {config.SALT_BYTES} bytes.")

    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_bytes,
        iterations,
    )
    return derived.hex(), salt_hex


def verify_password(
    password: str,
    expected_hash_hex: str,
    salt_hex: str,
    iterations: int = config.PBKDF2_ITERATIONS,
) -> bool:
    """Verify a password against stored hash and salt using constant-time comparison."""
    if not password or not expected_hash_hex or not salt_hex:
        return False
    try:
        candidate_hash_hex, _ = hash_password(
            password,
            salt_hex=salt_hex,
            iterations=iterations,
        )
    except ValueError:
        return False
    return hmac.compare_digest(candidate_hash_hex, expected_hash_hex)


@dataclass
class LoginRateLimiter:
    """Session-scoped login rate limiter.

    Note: In a Streamlit app, session state lives per browser session.
    Production deployments must enforce rate limiting server-side (e.g. by IP and account).
    """

    max_attempts: int = config.MAX_LOGIN_ATTEMPTS
    lockout_seconds: int = config.LOGIN_LOCKOUT_SECONDS
    state: MutableMapping[str, object] = field(default_factory=dict)

    def _get_attempts(self) -> int:
        return int(self.state.get("login_failed_attempts", 0))

    def _get_locked_until(self) -> float:
        return float(self.state.get("login_locked_until", 0.0))

    def is_locked(self, now: float | None = None) -> tuple[bool, int]:
        """Return (is_locked, remaining_seconds)."""
        current = time.monotonic() if now is None else now
        locked_until = self._get_locked_until()
        if locked_until > current:
            remaining = max(1, int(locked_until - current + 0.999))
            return True, remaining
        if locked_until > 0.0:
            # Lockout expired; reset counters
            self.reset()
        return False, 0

    def record_failure(self, now: float | None = None) -> tuple[bool, int]:
        """Record a failed sign-in attempt; return (is_now_locked, remaining_seconds)."""
        current = time.monotonic() if now is None else now
        locked, remaining = self.is_locked(now=current)
        if locked:
            return True, remaining
        attempts = self._get_attempts() + 1
        self.state["login_failed_attempts"] = attempts
        if attempts >= self.max_attempts:
            self.state["login_locked_until"] = current + self.lockout_seconds
            return True, self.lockout_seconds
        return False, 0

    def reset(self) -> None:
        """Clear failed attempts and lockout state after a successful sign-in."""
        self.state["login_failed_attempts"] = 0
        self.state["login_locked_until"] = 0.0
