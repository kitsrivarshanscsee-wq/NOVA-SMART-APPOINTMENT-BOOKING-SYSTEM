"""Tests for security utilities and authentication/admin enforcement."""

from __future__ import annotations

from pathlib import Path

import pytest

import config
from backend.security import (
    LoginRateLimiter,
    ValidationError,
    hash_password,
    normalize_email,
    validate_email,
    validate_name,
    validate_password_strength,
    verify_password,
)
from database.db import (
    AuthorizationError,
    DuplicateEmailError,
    authenticate_user,
    create_user,
    init_db,
    list_all_users,
)


def test_password_hashing_round_trip_and_wrong_password() -> None:
    """Password hashing produces distinct salted hashes and verifies accurately."""
    password = "StrongUser9!"
    pw_hash_1, salt_1 = hash_password(password)
    pw_hash_2, salt_2 = hash_password(password)

    assert salt_1 != salt_2
    assert pw_hash_1 != pw_hash_2
    assert len(bytes.fromhex(salt_1)) >= config.SALT_BYTES
    assert verify_password(password, pw_hash_1, salt_1) is True
    assert verify_password("WrongPassword9!", pw_hash_1, salt_1) is False


@pytest.mark.parametrize(
    "weak_pw",
    [
        "short1!",
        "password",
        "12345678",
        "aaaaaaaa",
        "abcdefgh",
        "        ",
    ],
)
def test_weak_passwords_rejected(weak_pw: str) -> None:
    """Obvious weak passwords fail validation with ValidationError."""
    with pytest.raises(ValidationError):
        validate_password_strength(weak_pw)


def test_email_normalization_and_validation() -> None:
    """Emails are trimmed, lowercased, and format-checked."""
    assert normalize_email("  Alice@Example.COM ") == "alice@example.com"
    assert validate_email("  Alice.Smith@nova.local ") == "alice.smith@nova.local"

    with pytest.raises(ValidationError):
        validate_email("not-an-email")
    with pytest.raises(ValidationError):
        validate_email("missing@tld")


def test_name_validation_limits() -> None:
    """Names reject empty strings, control chars, and overly long inputs."""
    assert validate_name("  Ada Lovelace ") == "Ada Lovelace"
    with pytest.raises(ValidationError):
        validate_name("   ")
    with pytest.raises(ValidationError):
        validate_name("A" * (config.MAX_NAME_LENGTH + 1))


def test_rate_limiter_lockout_and_reset() -> None:
    """Rate limiter locks out after 5 failed attempts for 60 seconds."""
    state: dict[str, object] = {}
    limiter = LoginRateLimiter(state=state)
    t = 1000.0

    for _ in range(4):
        locked, _ = limiter.record_failure(now=t)
        assert locked is False

    locked, remaining = limiter.record_failure(now=t)
    assert locked is True
    assert remaining == config.LOGIN_LOCKOUT_SECONDS

    still_locked, rem_mid = limiter.is_locked(now=t + 30)
    assert still_locked is True
    assert rem_mid == 30

    expired_locked, _ = limiter.is_locked(now=t + 61)
    assert expired_locked is False

    limiter.record_failure(now=t + 70)
    limiter.reset()
    assert limiter.is_locked(now=t + 70) == (False, 0)


def test_db_init_seeding_and_user_auth(tmp_path: Path) -> None:
    """DB seeding is idempotent and user registration/authentication works."""
    db_file = tmp_path / "test_nova.db"
    init_db(db_file)
    # Idempotent re-init should not raise
    init_db(db_file)

    admin = authenticate_user(config.DEFAULT_ADMIN_EMAIL, config.DEFAULT_ADMIN_PASSWORD, db_path=db_file)
    assert admin is not None
    assert admin["role"] == "admin"
    assert "password_hash" not in admin
    assert "salt" not in admin

    user = create_user("Bob Tester", "Bob@Example.com", "SecurePass1!", db_path=db_file)
    assert user["email"] == "bob@example.com"
    assert user["role"] == "user"

    # Duplicate email (different case) must fail
    with pytest.raises(DuplicateEmailError):
        create_user("Bob Two", "bob@example.com", "SecurePass2!", db_path=db_file)

    authed = authenticate_user("BOB@example.com", "SecurePass1!", db_path=db_file)
    assert authed is not None and authed["id"] == user["id"]
    assert authenticate_user("bob@example.com", "WrongPass1!", db_path=db_file) is None

    # Non-admin blocked from admin list_all_users
    with pytest.raises(AuthorizationError):
        list_all_users(user["id"], db_path=db_file)

    all_users = list_all_users(admin["id"], db_path=db_file)
    assert len(all_users) == 2
