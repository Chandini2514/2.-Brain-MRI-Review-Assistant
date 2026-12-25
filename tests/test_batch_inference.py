import unittest
import numpy as np
from PIL import Image

from inference import predict_images


CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]


class StubModel:
    def __init__(self, predictions: list[list[float]]) -> None:
        self.predictions = predictions
        self.received_batch = None

    def predict(self, image_batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        self.received_batch = image_batch
        return np.asarray(self.predictions)


class BatchInferenceTests(unittest.TestCase):
    def test_predicts_all_images_in_one_model_call(self) -> None:
        model = StubModel(
            [
                [0.8, 0.1, 0.05, 0.05],
                [0.05, 0.05, 0.1, 0.8],
            ]
        )
        images = [
            Image.new("RGB", (32, 24), color=(255, 0, 0)),
            Image.new("RGB", (24, 32), color=(0, 255, 0)),
        ]

        results = predict_images(model, images, CLASS_NAMES, (224, 224))

        self.assertEqual(model.received_batch.shape, (2, 224, 224, 3))
        self.assertEqual(
            [result["predicted_class"] for result in results],
            ["Glioma", "Pituitary"],
        )
        self.assertEqual([result["confidence"] for result in results], [0.8, 0.8])

    def test_rejects_invalid_probability_rows(self) -> None:
        model = StubModel([[0.7, 0.1, 0.1, 0.1], [0.2, 0.2, 0.2, 0.2]])
        images = [Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))]

        with self.assertRaisesRegex(ValueError, "valid probability distribution"):
            predict_images(model, images, CLASS_NAMES, (224, 224))

    def test_rejects_empty_batch(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one"):
            predict_images(StubModel([]), [], CLASS_NAMES, (224, 224))


if __name__ == "__main__":
    unittest.main()
