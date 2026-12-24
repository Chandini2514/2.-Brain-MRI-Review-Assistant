from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from pathlib import Path

from database import (
    DATABASE_PATH,
    create_user,
    get_user_by_email,
    get_user_by_id,
    get_user_profile,
    update_user_full_name,
    update_user_password_hash,
)


PASSWORD_ITERATIONS = 600_000
PASSWORD_MIN_LENGTH = 12
PASSWORD_MAX_LENGTH = 256
FULL_NAME_MAX_LENGTH = 100
EMAIL_MAX_LENGTH = 254


def _validate_full_name(full_name: str) -> str:
    if not isinstance(full_name, str):
        raise ValueError("Enter your full name.")
    normalized_name = " ".join(full_name.split())
    if not normalized_name:
        raise ValueError("Enter your full name.")
    if len(normalized_name) > FULL_NAME_MAX_LENGTH:
        raise ValueError(
            f"Full name must be no more than {FULL_NAME_MAX_LENGTH} characters."
        )
    return normalized_name


def _validate_email(email: str) -> str:
    if not isinstance(email, str):
        raise ValueError("Enter a valid email address.")
    normalized_email = email.strip().casefold()
    local_part, separator, domain = normalized_email.partition("@")
    if (
        not separator
        or not local_part
        or len(normalized_email) > EMAIL_MAX_LENGTH
        or any(character.isspace() for character in normalized_email)
        or "." not in domain
        or domain.startswith(".")
        or domain.endswith(".")
    ):
        raise ValueError("Enter a valid email address.")
    return normalized_email


def _validate_password(password: str) -> None:
    if not isinstance(password, str):
        raise ValueError("Enter a password.")
    if len(password) < PASSWORD_MIN_LENGTH:
        raise ValueError(
            f"Password must be at least {PASSWORD_MIN_LENGTH} characters long."
        )
    if len(password) > PASSWORD_MAX_LENGTH:
        raise ValueError(
            f"Password must be no more than {PASSWORD_MAX_LENGTH} characters long."
        )


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PASSWORD_ITERATIONS,
    )
    return (
        f"pbkdf2_sha256${PASSWORD_ITERATIONS}$"
        f"{salt.hex()}${password_hash.hex()}"
    )


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        algorithm, iteration_text, salt_hex, digest_hex = stored_hash.split("$")
        iterations = int(iteration_text)
        salt = bytes.fromhex(salt_hex)
        expected_digest = bytes.fromhex(digest_hex)
    except (AttributeError, ValueError):
        return False

    if (
        algorithm != "pbkdf2_sha256"
        or not 100_000 <= iterations <= 2_000_000
        or len(salt) != 16
        or len(expected_digest) != 32
    ):
        return False

    actual_digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(actual_digest, expected_digest)


def register_user(
    full_name: str,
    email: str,
    password: str,
    database_path: str | Path = DATABASE_PATH,
) -> dict:
    normalized_name = _validate_full_name(full_name)
    normalized_email = _validate_email(email)
    _validate_password(password)
    password_hash = _hash_password(password)
    try:
        user_id = create_user(
            normalized_name,
            normalized_email,
            password_hash,
            database_path,
        )
    except sqlite3.IntegrityError as error:
        if "users.email" in str(error):
            raise ValueError(
                "An account already exists for that email address."
            ) from None
        raise
    return {
        "id": user_id,
        "full_name": normalized_name,
        "email": normalized_email,
    }


def authenticate_user(
    email: str,
    password: str,
    database_path: str | Path = DATABASE_PATH,
) -> dict | None:
    if not isinstance(email, str) or not isinstance(password, str):
        return None
    normalized_email = email.strip().casefold()
    if (
        not normalized_email
        or len(normalized_email) > EMAIL_MAX_LENGTH
        or len(password) > PASSWORD_MAX_LENGTH
    ):
        return None

    user = get_user_by_email(normalized_email, database_path)
    if user is None or not _verify_password(password, user["password_hash"]):
        return None
    return {
        "id": user["id"],
        "full_name": user["full_name"],
        "email": user["email"],
    }


def update_profile_name(
    user_id: int,
    full_name: str,
    database_path: str | Path = DATABASE_PATH,
) -> dict:
    normalized_name = _validate_full_name(full_name)
    if not update_user_full_name(user_id, normalized_name, database_path):
        raise ValueError("This account could not be found.")
    profile = get_user_profile(user_id, database_path)
    if profile is None:
        raise ValueError("This account could not be found.")
    return profile


def change_password(
    user_id: int,
    current_password: str,
    new_password: str,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    if not isinstance(current_password, str) or len(current_password) > PASSWORD_MAX_LENGTH:
        raise ValueError("Current password is incorrect.")
    _validate_password(new_password)
    user = get_user_by_id(user_id, database_path)
    if user is None or not _verify_password(
        current_password,
        user["password_hash"],
    ):
        raise ValueError("Current password is incorrect.")
    if hmac.compare_digest(current_password, new_password):
        raise ValueError("Choose a new password that differs from the current password.")

    new_password_hash = _hash_password(new_password)
    updated = update_user_password_hash(
        user_id,
        user["password_hash"],
        new_password_hash,
        database_path,
    )
    if not updated:
        raise ValueError(
            "Password changed elsewhere; sign in again and retry if needed."
        )
