from __future__ import annotations

import csv
import io
import json
import math
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Sequence


DATABASE_PATH = Path(
    os.environ.get(
        "BRAIN_MRI_DATABASE_PATH",
        Path(__file__).resolve().parent
        / "data"
        / "brain_mri_assistant.sqlite3",
    )
)


@contextmanager
def _connection(
    database_path: str | Path = DATABASE_PATH,
) -> Iterator[sqlite3.Connection]:
    path = Path(database_path)
    connection = sqlite3.connect(path, timeout=10)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(database_path: str | Path = DATABASE_PATH) -> None:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _connection(path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL DEFAULT '',
                email TEXT,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        user_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(users)")
        }
        if "full_name" not in user_columns:
            connection.execute(
                "ALTER TABLE users ADD COLUMN full_name TEXT NOT NULL DEFAULT ''"
            )
        if "email" not in user_columns:
            connection.execute("ALTER TABLE users ADD COLUMN email TEXT")
        if "username" in user_columns:
            connection.execute(
                """
                UPDATE users
                SET email = lower(username)
                WHERE email IS NULL
                  AND instr(username, '@') > 1
                  AND instr(username, '.') > instr(username, '@') + 1
                  AND instr(username, ' ') = 0
                """
            )
        connection.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_unique
            ON users (email COLLATE NOCASE)
            WHERE email IS NOT NULL AND email != ''
            """
        )
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                prediction_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                image_filename TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
                probabilities_json TEXT NOT NULL,
                predicted_at TEXT NOT NULL,
                review_status TEXT NOT NULL DEFAULT 'Not recorded'
            );

            CREATE INDEX IF NOT EXISTS idx_prediction_history_user_time
            ON prediction_history (user_id, predicted_at DESC);
            """
        )
        history_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(prediction_history)")
        }
        if "review_status" not in history_columns:
            connection.execute(
                """
                ALTER TABLE prediction_history
                ADD COLUMN review_status TEXT NOT NULL DEFAULT 'Not recorded'
                """
            )


def create_user(
    full_name: str,
    email: str,
    password_hash: str,
    database_path: str | Path = DATABASE_PATH,
) -> int:
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connection(database_path) as connection:
        user_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(users)")
        }
        if "username" in user_columns:
            cursor = connection.execute(
                """
                INSERT INTO users (
                    username, full_name, email, password_hash, created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (email, full_name, email, password_hash, created_at),
            )
        else:
            cursor = connection.execute(
                """
                INSERT INTO users (full_name, email, password_hash, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (full_name, email, password_hash, created_at),
            )
        return int(cursor.lastrowid)


def get_user_by_email(
    email: str,
    database_path: str | Path = DATABASE_PATH,
) -> dict | None:
    with _connection(database_path) as connection:
        row = connection.execute(
            """
            SELECT id, full_name, email, password_hash
            FROM users
            WHERE email = ? COLLATE NOCASE
            """,
            (email,),
        ).fetchone()
    return dict(row) if row is not None else None


def get_user_by_id(
    user_id: int,
    database_path: str | Path = DATABASE_PATH,
) -> dict | None:
    _validate_user_id(user_id)
    with _connection(database_path) as connection:
        row = connection.execute(
            """
            SELECT id, full_name, email, password_hash, created_at
            FROM users
            WHERE id = ?
            """,
            (user_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def get_user_profile(
    user_id: int,
    database_path: str | Path = DATABASE_PATH,
) -> dict | None:
    _validate_user_id(user_id)
    with _connection(database_path) as connection:
        row = connection.execute(
            """
            SELECT id, full_name, email, created_at
            FROM users
            WHERE id = ?
            """,
            (user_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def update_user_full_name(
    user_id: int,
    full_name: str,
    database_path: str | Path = DATABASE_PATH,
) -> bool:
    _validate_user_id(user_id)
    if not isinstance(full_name, str) or not full_name.strip():
        raise ValueError("A full name is required.")
    with _connection(database_path) as connection:
        cursor = connection.execute(
            "UPDATE users SET full_name = ? WHERE id = ?",
            (full_name, user_id),
        )
        return cursor.rowcount == 1


def update_user_password_hash(
    user_id: int,
    expected_password_hash: str,
    new_password_hash: str,
    database_path: str | Path = DATABASE_PATH,
) -> bool:
    _validate_user_id(user_id)
    if not expected_password_hash or not new_password_hash:
        raise ValueError("Password hashes are required.")
    with _connection(database_path) as connection:
        cursor = connection.execute(
            """
            UPDATE users
            SET password_hash = ?
            WHERE id = ? AND password_hash = ?
            """,
            (new_password_hash, user_id, expected_password_hash),
        )
        return cursor.rowcount == 1


def _validate_user_id(user_id: int) -> None:
    if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id < 1:
        raise ValueError("A valid authenticated user ID is required.")


def save_prediction(
    user_id: int,
    image_filename: str,
    predicted_category: str,
    confidence: float,
    probabilities: Sequence[float],
    predicted_at: str,
    database_path: str | Path = DATABASE_PATH,
    review_status: str = "Not recorded",
) -> str:
    _validate_user_id(user_id)
    if not all(
        isinstance(value, str) and value
        for value in (image_filename, predicted_category, predicted_at)
    ):
        raise ValueError("Prediction filename, category, and timestamp are required.")
    if not isinstance(review_status, str) or not review_status.strip():
        raise ValueError("Prediction review status must be non-empty text.")
    try:
        confidence_value = float(confidence)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Prediction confidence must be a finite number.") from None
    if isinstance(confidence, bool) or not math.isfinite(confidence_value):
        raise ValueError("Prediction confidence must be a finite number.")
    if not 0 <= confidence_value <= 1:
        raise ValueError("Prediction confidence must be between 0 and 1.")
    if isinstance(probabilities, (str, bytes)):
        raise ValueError("Exactly four category probabilities are required.")
    try:
        probability_count = len(probabilities)
    except TypeError:
        raise ValueError("Exactly four category probabilities are required.") from None
    if probability_count != 4:
        raise ValueError("Exactly four category probabilities are required.")
    try:
        probability_values = [float(score) for score in probabilities]
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Category probabilities must be numeric.") from None
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in probability_values):
        raise ValueError("Category probabilities must be finite values between 0 and 1.")
    if not math.isclose(sum(probability_values), 1.0, abs_tol=1e-3):
        raise ValueError("Category probabilities must sum to 1.")

    prediction_id = uuid.uuid4().hex
    with _connection(database_path) as connection:
        connection.execute(
            """
            INSERT INTO prediction_history (
                prediction_id, user_id, image_filename, predicted_category,
                confidence, probabilities_json, predicted_at, review_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prediction_id,
                user_id,
                image_filename,
                predicted_category,
                confidence_value,
                json.dumps(probability_values, separators=(",", ":")),
                predicted_at,
                review_status,
            ),
        )
    return prediction_id


def list_user_predictions(
    user_id: int,
    database_path: str | Path = DATABASE_PATH,
) -> list[dict]:
    _validate_user_id(user_id)
    with _connection(database_path) as connection:
        rows = connection.execute(
            """
            SELECT prediction_id, user_id, image_filename, predicted_category,
                   confidence, probabilities_json, predicted_at, review_status
            FROM prediction_history
            WHERE user_id = ?
            ORDER BY predicted_at DESC, prediction_id DESC
            """,
            (user_id,),
        ).fetchall()

    predictions = []
    for row in rows:
        prediction = dict(row)
        raw_probabilities = json.loads(prediction.pop("probabilities_json"))
        if (
            not isinstance(raw_probabilities, list)
            or len(raw_probabilities) != 4
            or any(
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not 0 <= score <= 1
                for score in raw_probabilities
            )
            or not math.isclose(sum(raw_probabilities), 1.0, abs_tol=1e-3)
        ):
            raise ValueError(
                f"Stored probabilities are invalid for prediction "
                f"{prediction['prediction_id']}."
            )
        prediction["probabilities"] = raw_probabilities
        predictions.append(prediction)
    return predictions


def count_user_predictions(
    user_id: int,
    database_path: str | Path = DATABASE_PATH,
) -> int:
    _validate_user_id(user_id)
    with _connection(database_path) as connection:
        row = connection.execute(
            """
            SELECT COUNT(*) AS prediction_count
            FROM prediction_history
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
    return int(row["prediction_count"])


def delete_user_prediction(
    user_id: int,
    prediction_id: str,
    database_path: str | Path = DATABASE_PATH,
) -> bool:
    _validate_user_id(user_id)
    with _connection(database_path) as connection:
        cursor = connection.execute(
            """
            DELETE FROM prediction_history
            WHERE prediction_id = ? AND user_id = ?
            """,
            (prediction_id, user_id),
        )
        return cursor.rowcount == 1


def clear_user_predictions(
    user_id: int,
    database_path: str | Path = DATABASE_PATH,
) -> int:
    _validate_user_id(user_id)
    with _connection(database_path) as connection:
        cursor = connection.execute(
            "DELETE FROM prediction_history WHERE user_id = ?",
            (user_id,),
        )
        return cursor.rowcount


def build_history_csv(
    predictions: Sequence[dict],
    class_names: Sequence[str],
) -> bytes:
    if len(class_names) != 4:
        raise ValueError("Four class names are required to export prediction history.")

    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(
        [
            "Prediction ID",
            "User ID",
            "Image filename",
            "Predicted MRI category",
            "Confidence (%)",
            *(f"Probability - {class_name} (%)" for class_name in class_names),
            "Review status",
            "Prediction date and time",
        ]
    )
    for prediction in predictions:
        probabilities = prediction["probabilities"]
        if len(probabilities) != len(class_names):
            raise ValueError("Saved prediction has an unexpected probability count.")
        writer.writerow(
            [
                _spreadsheet_safe(prediction["prediction_id"]),
                prediction["user_id"],
                _spreadsheet_safe(prediction["image_filename"]),
                _spreadsheet_safe(prediction["predicted_category"]),
                f"{float(prediction['confidence']) * 100:.4f}",
                *(f"{float(score) * 100:.4f}" for score in probabilities),
                _spreadsheet_safe(prediction.get("review_status") or "Not recorded"),
                _spreadsheet_safe(prediction["predicted_at"]),
            ]
        )
    return output.getvalue().encode("utf-8")


def _spreadsheet_safe(value: object) -> str:
    text = str(value)
    if text.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + text
    return text
