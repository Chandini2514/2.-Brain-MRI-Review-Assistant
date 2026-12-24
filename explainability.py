from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from matplotlib import colormaps
from PIL import Image


@dataclass(frozen=True)
class GradCamVisualization:
    heatmap: Image.Image
    overlay: Image.Image
    target_layer_name: str


def generate_gradcam(
    model: tf.keras.Model,
    image: Image.Image,
    class_index: int,
) -> GradCamVisualization:
    input_shape = model.input_shape
    if (
        not isinstance(input_shape, tuple)
        or len(input_shape) != 4
        or input_shape[-1] != 3
        or not all(isinstance(size, int) and size > 0 for size in input_shape[1:3])
    ):
        raise ValueError(
            "Grad-CAM requires a built model with a fixed RGB image input shape."
        )

    output_shape = model.output_shape
    if (
        not isinstance(output_shape, tuple)
        or len(output_shape) != 2
        or not isinstance(output_shape[-1], int)
        or isinstance(class_index, bool)
        or not isinstance(class_index, int)
        or not 0 <= class_index < output_shape[-1]
    ):
        raise ValueError("Grad-CAM received an invalid model output or class index.")

    convolutional_layers = [
        layer for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)
    ]
    if not convolutional_layers:
        raise ValueError("The saved model has no Conv2D layer for Grad-CAM.")
    target_layer = convolutional_layers[-1]

    try:
        feature_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model.outputs[0]],
        )
    except (AttributeError, IndexError, ValueError) as error:
        raise ValueError(
            "The final convolutional layer is not connected to the model output."
        ) from error

    model_height, model_width = input_shape[1:3]
    resized_image = image.convert("RGB").resize(
        (model_width, model_height),
        resample=Image.Resampling.BILINEAR,
    )
    image_array = np.asarray(resized_image, dtype=np.float32)
    input_tensor = tf.convert_to_tensor(np.expand_dims(image_array, axis=0))

    with tf.GradientTape() as tape:
        feature_maps, predictions = feature_model(input_tensor, training=False)
        if feature_maps.shape.rank != 4:
            raise ValueError("The selected convolutional layer has an invalid output.")
        if predictions.shape.rank != 2 or predictions.shape[-1] != output_shape[-1]:
            raise ValueError("The model returned an invalid prediction tensor.")
        target_score = predictions[:, class_index]

    prediction_values = np.asarray(predictions[0], dtype=np.float64)
    if not np.all(np.isfinite(prediction_values)):
        raise ValueError("The model returned non-finite scores during Grad-CAM.")
    if int(np.argmax(prediction_values)) != class_index:
        raise ValueError("Grad-CAM target must match the model's predicted category.")

    gradients = tape.gradient(target_score, feature_maps)
    if gradients is None:
        raise ValueError(
            "Gradients are unavailable for the final convolutional layer."
        )
    if not bool(tf.reduce_all(tf.math.is_finite(gradients)).numpy()):
        raise ValueError("Grad-CAM gradients contain non-finite values.")
    if not bool(tf.reduce_all(tf.math.is_finite(feature_maps)).numpy()):
        raise ValueError("Convolutional features contain non-finite values.")

    channel_weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    raw_heatmap = tf.nn.relu(
        tf.reduce_sum(feature_maps[0] * channel_weights, axis=-1)
    )
    resized_heatmap = tf.image.resize(
        raw_heatmap[..., tf.newaxis],
        (model_height, model_width),
        method="bilinear",
    )[..., 0]
    maximum = tf.reduce_max(resized_heatmap)
    if not bool(tf.math.is_finite(maximum).numpy()) or float(maximum.numpy()) <= 0:
        raise ValueError("Grad-CAM produced an empty or invalid heatmap.")

    normalized_heatmap = np.asarray(resized_heatmap / maximum, dtype=np.float32)
    if not np.all(np.isfinite(normalized_heatmap)):
        raise ValueError("The normalized Grad-CAM heatmap is invalid.")

    colorized_heatmap = np.asarray(
        colormaps["jet"](normalized_heatmap)[..., :3] * 255,
        dtype=np.uint8,
    )
    heatmap_image = Image.fromarray(colorized_heatmap)
    overlay_image = Image.blend(resized_image, heatmap_image, alpha=0.38)
    return GradCamVisualization(
        heatmap=heatmap_image,
        overlay=overlay_image,
        target_layer_name=target_layer.name,
    )
