"""Evaluate the saved CNN on the untouched independent test split."""

import json
from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)

from dataset_pipeline import (
    CLASS_NAMES,
    DATASET_DIR,
    IMAGE_SIZE,
    records_from_manifest,
)


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "brain_mri_model.keras"
CLASS_NAMES_PATH = PROJECT_DIR / "models" / "class_names.json"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
SPLIT_MANIFEST_PATH = OUTPUTS_DIR / "data_split.json"
TRAINING_HISTORY_PATH = OUTPUTS_DIR / "training_history.json"
BATCH_SIZE = 16
AUTOTUNE = tf.data.AUTOTUNE


def build_dataset(records: list) -> tf.data.Dataset:
    if not records:
        raise ValueError("Cannot evaluate an empty dataset split.")
    file_paths = np.asarray([str(record.path) for record in records])
    labels = np.asarray([record.class_index for record in records], dtype=np.int32)
    dataset = tf.data.Dataset.from_tensor_slices((file_paths, labels))

    def load_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(
            image_bytes,
            channels=3,
            expand_animations=False,
        )
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE, method="bilinear")
        return image, tf.one_hot(label, depth=len(CLASS_NAMES))

    return (
        dataset.map(
            load_image,
            num_parallel_calls=AUTOTUNE,
            deterministic=True,
        )
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )


def load_split_records() -> tuple[dict[str, list], dict]:
    if not SPLIT_MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Split manifest is missing: {SPLIT_MANIFEST_PATH}. "
            "Run check_dataset.py and then train.py first."
        )
    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("class_names") != CLASS_NAMES:
        raise ValueError("Split manifest class order does not match the CNN mapping.")
    if Path(manifest.get("dataset_path", "")).resolve() != DATASET_DIR.resolve():
        raise ValueError("Split manifest points to a different dataset path.")

    required_splits = {"train", "validation", "test"}
    if set(manifest.get("splits", {})) != required_splits:
        raise ValueError("Split manifest must contain train, validation, and test.")
    splits = {
        name: records_from_manifest(entries, DATASET_DIR)
        for name, entries in manifest["splits"].items()
    }

    hashes = {
        name: {record.sha256 for record in split_records}
        for name, split_records in splits.items()
    }
    if (
        hashes["train"] & hashes["validation"]
        or hashes["train"] & hashes["test"]
        or hashes["validation"] & hashes["test"]
    ):
        raise ValueError("Duplicate-image leakage exists in the saved split manifest.")
    return splits, manifest


def evaluate_split(
    model: tf.keras.Model,
    records: list,
) -> tuple[dict, list[int], list[int]]:
    dataset = build_dataset(records)
    metrics = model.evaluate(dataset, verbose=0, return_dict=True)
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    for images, labels in dataset:
        predictions = model.predict(images, verbose=0)
        true_labels.extend(np.argmax(labels.numpy(), axis=1).tolist())
        predicted_labels.extend(np.argmax(predictions, axis=1).tolist())
    if not true_labels:
        raise ValueError("Evaluation split contains no samples.")

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=range(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=range(len(CLASS_NAMES)),
    )
    results = {
        "evaluation_type": "independent_test",
        "samples": len(true_labels),
        "loss": float(metrics["loss"]),
        "accuracy": float(metrics["accuracy"]),
        "class_names": CLASS_NAMES,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }
    return results, true_labels, predicted_labels


def save_confusion_matrix(
    matrix: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )
    display.plot(cmap="Blues", xticks_rotation=35, values_format="d")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_json(output_path: Path, payload: dict) -> None:
    temporary_path = output_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary_path, output_path)


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for required_file in (MODEL_PATH, CLASS_NAMES_PATH, TRAINING_HISTORY_PATH):
        if not required_file.is_file():
            raise FileNotFoundError(f"Required training artifact is missing: {required_file}")
    class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    if class_names != CLASS_NAMES:
        raise ValueError(
            "models/class_names.json does not match the class order used by training."
        )

    splits, manifest = load_split_records()
    model = tf.keras.models.load_model(MODEL_PATH)
    expected_input = (None, IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    expected_output = (None, len(CLASS_NAMES))
    if model.input_shape != expected_input:
        raise ValueError(f"Unexpected model input shape: {model.input_shape}")
    if model.output_shape != expected_output:
        raise ValueError(f"Unexpected model output shape: {model.output_shape}")

    validation_results, validation_true, validation_predicted = evaluate_split(
        model, splits["validation"]
    )
    test_results, test_true, test_predicted = evaluate_split(
        model, splits["test"]
    )
    validation_results.update(
        {
            "evaluation_type": "validation",
            "dataset_path": str(DATASET_DIR),
            "validation_split": 0.15,
            "seed": manifest["seed"],
            "image_size": list(IMAGE_SIZE),
            "validation_samples": validation_results.pop("samples"),
            "validation_loss": validation_results.pop("loss"),
            "validation_accuracy": validation_results.pop("accuracy"),
        }
    )
    test_results.update(
        {
            "dataset_path": str(DATASET_DIR),
            "split": "independent_test",
            "seed": manifest["seed"],
            "image_size": list(IMAGE_SIZE),
            "split_samples": {
                name: len(split_records) for name, split_records in splits.items()
            },
        }
    )

    save_json(OUTPUTS_DIR / "validation_results.json", validation_results)
    save_json(OUTPUTS_DIR / "test_results.json", test_results)
    save_confusion_matrix(
        confusion_matrix(
            validation_true,
            validation_predicted,
            labels=range(len(CLASS_NAMES)),
        ),
        OUTPUTS_DIR / "validation_confusion_matrix.png",
        "Brain MRI Classification — Validation Results",
    )
    save_confusion_matrix(
        confusion_matrix(test_true, test_predicted, labels=range(len(CLASS_NAMES))),
        OUTPUTS_DIR / "confusion_matrix.png",
        "Brain MRI Classification — Independent Test Results",
    )

    training_history = json.loads(TRAINING_HISTORY_PATH.read_text(encoding="utf-8"))
    best_metrics = training_history["best_metrics"]
    report_text = [
        "BRAIN MRI CNN EVALUATION REPORT",
        "=" * 34,
        "",
        f"Dataset: {DATASET_DIR}",
        f"Random seed: {manifest['seed']}",
        f"Image size: {IMAGE_SIZE[0]} x {IMAGE_SIZE[1]}",
        f"Class order: {', '.join(CLASS_NAMES)}",
        "",
        "TRAINING (best validation-loss epoch)",
        f"Best epoch: {training_history['best_epoch']}",
        f"Training accuracy: {best_metrics['accuracy']:.6f}",
        f"Training loss: {best_metrics['loss']:.6f}",
        f"Validation accuracy: {best_metrics['val_accuracy']:.6f}",
        f"Validation loss: {best_metrics['val_loss']:.6f}",
        "",
        "VALIDATION SPLIT",
        f"Samples: {validation_results['validation_samples']}",
        f"Accuracy: {validation_results['validation_accuracy']:.6f}",
        f"Loss: {validation_results['validation_loss']:.6f}",
        "",
        "INDEPENDENT TEST SPLIT (not used for training or checkpoint selection)",
        f"Samples: {test_results['samples']}",
        f"Accuracy: {test_results['accuracy']:.6f}",
        f"Loss: {test_results['loss']:.6f}",
        "",
        "Independent test classification report:",
        classification_report(
            test_true,
            test_predicted,
            labels=range(len(CLASS_NAMES)),
            target_names=CLASS_NAMES,
            zero_division=0,
        ),
        "Independent test confusion matrix (rows=actual, columns=predicted):",
        str(test_results["confusion_matrix"]),
    ]
    report_path = OUTPUTS_DIR / "evaluation_report.txt"
    report_path.write_text("\n".join(report_text) + "\n", encoding="utf-8")

    print("\nIndependent test evaluation completed.")
    print(f"Test accuracy: {test_results['accuracy']:.6f}")
    print(f"Test loss: {test_results['loss']:.6f}")
    print("Independent test classification report:")
    print(
        classification_report(
            test_true,
            test_predicted,
            labels=range(len(CLASS_NAMES)),
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )
    print(f"Test confusion matrix: {OUTPUTS_DIR / 'confusion_matrix.png'}")
    print(f"Readable report: {report_path}")
    print(f"Test metrics JSON: {OUTPUTS_DIR / 'test_results.json'}")


if __name__ == "__main__":
    main()
