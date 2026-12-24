import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from auth import (
    authenticate_user,
    change_password,
    register_user,
    update_profile_name,
)
from database import get_user_by_email, get_user_profile, initialize_database
from explainability import generate_gradcam
from pdf_report import build_prediction_pdf


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "brain_mri_model.keras"
MRI_SAMPLE_PATH = (
    PROJECT_DIR.parent
    / "Dataset"
    / "Training"
    / "glioma"
    / "Tr-glTr_0000.jpg"
)
CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]


class UserProfileSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "profile.sqlite3"
        initialize_database(self.database_path)
        self.alice = register_user(
            "Alice Example",
            "alice@example.com",
            "current-password-123",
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

    def test_profile_update_is_scoped_to_the_selected_account(self) -> None:
        alice_before = get_user_profile(self.alice["id"], self.database_path)
        bob_before = get_user_profile(self.bob["id"], self.database_path)
        self.assertIsNotNone(alice_before)
        self.assertIsNotNone(bob_before)
        self.assertTrue(alice_before["created_at"])
        self.assertEqual(alice_before["email"], "alice@example.com")

        updated = update_profile_name(
            self.alice["id"],
            "  Alice   Updated  ",
            self.database_path,
        )
        bob_after = get_user_profile(self.bob["id"], self.database_path)
        self.assertEqual(updated["full_name"], "Alice Updated")
        self.assertEqual(updated["email"], "alice@example.com")
        self.assertEqual(bob_after["full_name"], "Bob Example")

    def test_password_change_requires_current_password_and_keeps_hashes(self) -> None:
        original = get_user_by_email("alice@example.com", self.database_path)
        self.assertIsNotNone(original)
        self.assertNotEqual(original["password_hash"], "current-password-123")

        with self.assertRaisesRegex(ValueError, "Current password is incorrect"):
            change_password(
                self.alice["id"],
                "wrong-current-password",
                "new-password-456",
                self.database_path,
            )
        with self.assertRaisesRegex(ValueError, "Current password is incorrect"):
            change_password(
                self.bob["id"],
                "current-password-123",
                "new-password-456",
                self.database_path,
            )
        with self.assertRaisesRegex(ValueError, "differs from the current"):
            change_password(
                self.alice["id"],
                "current-password-123",
                "current-password-123",
                self.database_path,
            )
        with self.assertRaisesRegex(ValueError, "at least 12"):
            change_password(
                self.alice["id"],
                "current-password-123",
                "short",
                self.database_path,
            )

        change_password(
            self.alice["id"],
            "current-password-123",
            "new-password-456",
            self.database_path,
        )
        updated = get_user_by_email("alice@example.com", self.database_path)
        self.assertIsNotNone(updated)
        self.assertNotEqual(updated["password_hash"], "new-password-456")
        self.assertNotEqual(updated["password_hash"], original["password_hash"])
        self.assertIsNone(
            authenticate_user(
                "alice@example.com",
                "current-password-123",
                self.database_path,
            )
        )
        self.assertIsNotNone(
            authenticate_user(
                "alice@example.com",
                "new-password-456",
                self.database_path,
            )
        )


class PredictionPdfTests(unittest.TestCase):
    def test_pdf_contains_the_actual_prediction_details(self) -> None:
        result = {
            "filename": "sample-glioma.jpg",
            "predicted_class": "Glioma",
            "confidence": 0.81,
            "probabilities": [0.81, 0.07, 0.08, 0.04],
            "timestamp": "2026-12-24T09:30:00+05:30",
            "image_dimensions": (512, 384),
            "review_status": (
                "Manual user confirmation; not automatically verified as an MRI"
            ),
        }
        pdf = build_prediction_pdf(result, CLASS_NAMES)

        self.assertTrue(pdf.startswith(b"%PDF-"))
        for expected_text in (
            b"Brain MRI Review Assistant",
            b"LOGO",
            b"PLACEHOLDER",
            b"Report generated",
            b"sample-glioma.jpg",
            b"Glioma",
            b"81.00%",
            b"Meningioma",
            b"7.00%",
            b"No Tumor",
            b"Pituitary",
            b"512",
            b"384",
            b"224",
            b"Existing custom CNN",
            b"Review status",
            b"Manual user confirmation; not automatically verified as an MRI",
            b"AI-generated preliminary review summary",
            b"next-highest score",
            b"not medical diagnoses",
        ):
            self.assertIn(expected_text, pdf)

    def test_pdf_rejects_scores_that_do_not_match_prediction(self) -> None:
        result = {
            "filename": "sample.jpg",
            "predicted_class": "Glioma",
            "confidence": 0.7,
            "probabilities": [0.4, 0.3, 0.2, 0.1],
            "timestamp": "2026-12-24T09:30:00+05:30",
            "image_dimensions": (224, 224),
        }
        with self.assertRaisesRegex(ValueError, "confidence does not match"):
            build_prediction_pdf(result, CLASS_NAMES)


@unittest.skipUnless(
    MODEL_PATH.is_file() and MRI_SAMPLE_PATH.is_file(),
    "The saved CNN or sample MRI image is unavailable in this checkout.",
)
class ExistingModelGradCamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = tf.keras.models.load_model(MODEL_PATH)
        with Image.open(MRI_SAMPLE_PATH) as source_image:
            cls.image = source_image.convert("RGB")

    def test_final_convolution_gradcam_is_finite_and_nonempty(self) -> None:
        weights_before = [weight.copy() for weight in self.model.get_weights()]
        prediction = self.model.predict(
            np.expand_dims(
                np.asarray(
                    self.image.resize((224, 224), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                ),
                axis=0,
            ),
            verbose=0,
        )[0]
        target_index = int(np.argmax(prediction))

        visualization = generate_gradcam(
            self.model,
            self.image,
            target_index,
        )
        heatmap = np.asarray(visualization.heatmap)
        overlay = np.asarray(visualization.overlay)
        weights_after = self.model.get_weights()

        self.assertEqual(visualization.target_layer_name, "conv2d_2")
        self.assertEqual(heatmap.shape, (224, 224, 3))
        self.assertEqual(overlay.shape, (224, 224, 3))
        self.assertTrue(np.isfinite(heatmap).all())
        self.assertGreater(int(heatmap.max()), int(heatmap.min()))
        self.assertTrue(
            all(
                np.array_equal(before, after)
                for before, after in zip(weights_before, weights_after)
            )
        )


if __name__ == "__main__":
    unittest.main()
