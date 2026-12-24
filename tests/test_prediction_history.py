import csv
import io
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from auth import authenticate_user, register_user
from database import (
    build_history_csv,
    clear_user_predictions,
    count_user_predictions,
    delete_user_prediction,
    get_user_by_email,
    initialize_database,
    list_user_predictions,
    save_prediction,
)


CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]


class PredictionHistoryDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "test.sqlite3"
        initialize_database(self.database_path)
        self.alice = register_user(
            "Alice Example",
            "alice@example.com",
            "safe-password-123",
            self.database_path,
        )
        self.bob = register_user(
            "Bob Example",
            "bob@example.com",
            "another-password-456",
            self.database_path,
        )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_passwords_are_hashed_and_login_checks_credentials(self) -> None:
        stored_user = get_user_by_email("alice@example.com", self.database_path)
        self.assertIsNotNone(stored_user)
        self.assertTrue(stored_user["password_hash"].startswith("pbkdf2_sha256$"))
        self.assertNotEqual(stored_user["password_hash"], "safe-password-123")
        self.assertEqual(stored_user["full_name"], "Alice Example")
        self.assertIsNotNone(
            authenticate_user("ALICE@EXAMPLE.COM", "safe-password-123", self.database_path)
        )
        self.assertIsNone(
            authenticate_user("alice@example.com", "wrong-password", self.database_path)
        )
        with self.assertRaisesRegex(ValueError, "already exists"):
            register_user(
                "Another Alice",
                "ALICE@EXAMPLE.COM",
                "different-safe-password-456",
                self.database_path,
            )

    def test_registration_validates_email_and_password(self) -> None:
        with self.assertRaisesRegex(ValueError, "valid email"):
            register_user(
                "Test User",
                "not-an-email",
                "safe-password-123",
                self.database_path,
            )
        with self.assertRaisesRegex(ValueError, "at least 12"):
            register_user(
                "Test User",
                "test@example.com",
                "short",
                self.database_path,
            )

    def test_legacy_username_database_migrates_email_without_changing_user_id(self) -> None:
        legacy_path = Path(self.temporary_directory.name) / "legacy.sqlite3"
        with closing(sqlite3.connect(legacy_path)) as connection, connection:
            connection.execute(
                """
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                INSERT INTO users (id, username, password_hash, created_at)
                VALUES (7, 'legacy@example.com', 'legacy-hash', '2026-01-01')
                """
            )

        initialize_database(legacy_path)
        migrated_user = get_user_by_email("legacy@example.com", legacy_path)
        self.assertIsNotNone(migrated_user)
        self.assertEqual(migrated_user["id"], 7)
        self.assertEqual(migrated_user["password_hash"], "legacy-hash")

    def test_history_crud_and_csv_are_scoped_to_the_owner(self) -> None:
        alice_first = save_prediction(
            self.alice["id"],
            "scan-one.jpg",
            "Glioma",
            0.91,
            [0.91, 0.04, 0.03, 0.02],
            "2026-12-23T12:00:00+00:00",
            self.database_path,
            review_status=(
                "Manual user confirmation; not automatically verified as an MRI"
            ),
        )
        alice_second = save_prediction(
            self.alice["id"],
            "scan-two.png",
            "Pituitary",
            0.82,
            [0.05, 0.06, 0.07, 0.82],
            "2026-12-23T12:01:00+00:00",
            self.database_path,
            review_status=(
                "Manual user confirmation; not automatically verified as an MRI"
            ),
        )
        bob_record = save_prediction(
            self.bob["id"],
            "bob-scan.jpg",
            "Meningioma",
            0.78,
            [0.10, 0.78, 0.07, 0.05],
            "2026-12-23T12:02:00+00:00",
            self.database_path,
            review_status=(
                "Manual user confirmation; not automatically verified as an MRI"
            ),
        )

        alice_history = list_user_predictions(self.alice["id"], self.database_path)
        bob_history = list_user_predictions(self.bob["id"], self.database_path)
        self.assertEqual(count_user_predictions(self.alice["id"], self.database_path), 2)
        self.assertEqual(count_user_predictions(self.bob["id"], self.database_path), 1)
        self.assertEqual(
            {item["prediction_id"] for item in alice_history},
            {alice_first, alice_second},
        )
        self.assertEqual(
            alice_history[0]["review_status"],
            "Manual user confirmation; not automatically verified as an MRI",
        )
        self.assertEqual([item["prediction_id"] for item in bob_history], [bob_record])
        self.assertEqual(alice_history[0]["probabilities"], [0.05, 0.06, 0.07, 0.82])

        self.assertFalse(
            delete_user_prediction(self.bob["id"], alice_first, self.database_path)
        )
        self.assertEqual(len(list_user_predictions(self.alice["id"], self.database_path)), 2)
        self.assertTrue(
            delete_user_prediction(self.alice["id"], alice_first, self.database_path)
        )
        self.assertEqual(count_user_predictions(self.alice["id"], self.database_path), 1)
        self.assertEqual(clear_user_predictions(self.alice["id"], self.database_path), 1)
        self.assertEqual(count_user_predictions(self.alice["id"], self.database_path), 0)
        self.assertEqual(list_user_predictions(self.alice["id"], self.database_path), [])
        self.assertEqual(len(list_user_predictions(self.bob["id"], self.database_path)), 1)

        csv_text = build_history_csv(bob_history, CLASS_NAMES).decode("utf-8")
        csv_record = next(csv.DictReader(io.StringIO(csv_text)))
        self.assertEqual(csv_record["Prediction ID"], bob_record)
        self.assertEqual(csv_record["User ID"], str(self.bob["id"]))
        self.assertEqual(csv_record["Image filename"], "bob-scan.jpg")
        self.assertEqual(csv_record["Predicted MRI category"], "Meningioma")
        self.assertEqual(csv_record["Probability - Pituitary (%)"], "5.0000")
        self.assertEqual(
            csv_record["Review status"],
            "Manual user confirmation; not automatically verified as an MRI",
        )

    def test_legacy_history_migrates_with_unknown_review_status(self) -> None:
        legacy_path = Path(self.temporary_directory.name) / "legacy-history.sqlite3"
        with closing(sqlite3.connect(legacy_path)) as connection, connection:
            connection.execute(
                """
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY,
                    full_name TEXT NOT NULL DEFAULT '',
                    email TEXT,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                INSERT INTO users (id, full_name, email, password_hash, created_at)
                VALUES (1, 'Legacy User', 'legacy@example.com', 'hash', '2026-01-01')
                """
            )
            connection.execute(
                """
                CREATE TABLE prediction_history (
                    prediction_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    image_filename TEXT NOT NULL,
                    predicted_category TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    probabilities_json TEXT NOT NULL,
                    predicted_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                INSERT INTO prediction_history (
                    prediction_id, user_id, image_filename, predicted_category,
                    confidence, probabilities_json, predicted_at
                )
                VALUES ('legacy-id', 1, 'old-scan.jpg', 'Glioma', 0.8,
                        '[0.8,0.1,0.05,0.05]', '2026-01-01T00:00:00+00:00')
                """
            )

        initialize_database(legacy_path)
        history = list_user_predictions(1, legacy_path)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["review_status"], "Not recorded")


if __name__ == "__main__":
    unittest.main()
