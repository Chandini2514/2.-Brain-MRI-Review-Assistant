from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image


def predict_images(
    model: Any,
    images: Sequence[Image.Image],
    class_names: Sequence[str],
    image_size: tuple[int, int],
) -> list[dict]:
    if not images:
        raise ValueError("Select at least one confirmed image to analyze.")

    image_arrays = [
        np.asarray(
            image.resize(image_size, resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        for image in images
    ]
    image_batch = np.stack(image_arrays)
    predictions = np.asarray(model.predict(image_batch, verbose=0), dtype=np.float64)

    expected_shape = (len(images), len(class_names))
    if predictions.shape != expected_shape:
        raise ValueError("The model returned an unexpected number of class scores.")
    if not np.all(np.isfinite(predictions)):
        raise ValueError("The model returned non-finite class scores.")
    if not np.all(np.isclose(np.sum(predictions, axis=1), 1.0, atol=1e-3)):
        raise ValueError("The model output was not a valid probability distribution.")

    results = []
    for scores in predictions:
        predicted_index = int(np.argmax(scores))
        alternative_scores = scores.copy()
        alternative_scores[predicted_index] = -np.inf
        alternative_index = int(np.argmax(alternative_scores))
        results.append(
            {
                "predicted_class": class_names[predicted_index],
                "confidence": float(scores[predicted_index]),
                "alternative_class": class_names[alternative_index],
                "alternative_score": float(scores[alternative_index]),
                "score_gap": float(
                    scores[predicted_index] - scores[alternative_index]
                ),
                "probabilities": scores.tolist(),
            }
        )
    return results
