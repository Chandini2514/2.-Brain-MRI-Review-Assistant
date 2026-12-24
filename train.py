"""Train the custom CNN on a reproducible, leakage-resistant dataset split."""

import json
import os
from pathlib import Path
import shutil
from datetime import datetime

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from dataset_pipeline import (
    CLASS_NAMES,
    DATASET_DIR,
    IMAGE_SIZE,
    SEED,
    ImageRecord,
    create_stratified_group_splits,
    find_duplicate_groups,
    scan_dataset,
    summarize_splits,
)


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
MODEL_PATH = MODEL_DIR / "brain_mri_model.keras"
CHECKPOINT_PATH = MODEL_DIR / "brain_mri_model.candidate.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
SPLIT_MANIFEST_PATH = OUTPUTS_DIR / "data_split.json"

BATCH_SIZE = 16
EPOCHS = 20
EARLY_STOPPING_PATIENCE = 4
AUTOTUNE = tf.data.AUTOTUNE


def build_dataset(
    records: list[ImageRecord],
    *,
    batch_size: int,
    shuffle: bool = False,
) -> tf.data.Dataset:
    if not records:
        raise ValueError("Cannot build a TensorFlow dataset from an empty split.")

    file_paths = np.asarray([str(record.path) for record in records])
    labels = np.asarray([record.class_index for record in records], dtype=np.int32)
    dataset = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(records),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    def load_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(
            image_bytes,
            channels=3,
            expand_animations=False,
        )
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE, method="bilinear")
        one_hot_label = tf.one_hot(label, depth=len(CLASS_NAMES))
        return image, one_hot_label

    return (
        dataset.map(
            load_image,
            num_parallel_calls=AUTOTUNE,
            deterministic=True,
        )
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )


def build_model() -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(*IMAGE_SIZE, 3)),
            tf.keras.layers.Rescaling(1.0 / 255.0),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax"),
        ],
        name="brain_mri_cnn",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_split_manifest(
    splits: dict[str, list[ImageRecord]],
    split_summary: dict,
) -> None:
    manifest = {
        "seed": SEED,
        "image_size": list(IMAGE_SIZE),
        "class_names": CLASS_NAMES,
        "dataset_path": str(DATASET_DIR),
        "split_summary": split_summary,
        "splits": {
            split_name: [
                {
                    "relative_path": record.path.relative_to(DATASET_DIR).as_posix(),
                    "class_index": record.class_index,
                    "sha256": record.sha256,
                }
                for record in split_records
            ]
            for split_name, split_records in splits.items()
        },
    }
    temporary_path = SPLIT_MANIFEST_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary_path, SPLIT_MANIFEST_PATH)


def save_history(history: tf.keras.callbacks.History) -> dict:
    history_values = {
        name: [float(value) for value in values]
        for name, values in history.history.items()
    }
    validation_losses = history_values.get("val_loss")
    if not validation_losses:
        raise ValueError("Training did not produce validation-loss history.")
    best_epoch = int(np.argmin(validation_losses)) + 1
    result = {
        "epochs_completed": len(validation_losses),
        "best_epoch": best_epoch,
        "monitor": "val_loss",
        "history": history_values,
        "best_metrics": {
            metric_name: values[best_epoch - 1]
            for metric_name, values in history_values.items()
        },
    }
    history_path = OUTPUTS_DIR / "training_history.json"
    temporary_path = history_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(temporary_path, history_path)
    return result


def save_training_plots(history: dict) -> None:
    values = history["history"]
    epochs = range(1, history["epochs_completed"] + 1)

    for metric, title, filename, ylabel in (
        ("accuracy", "Training and validation accuracy", "training_accuracy.png", "Accuracy"),
        ("loss", "Training and validation loss", "training_loss.png", "Loss"),
    ):
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.plot(epochs, values[metric], label="Training")
        axis.plot(epochs, values[f"val_{metric}"], label="Validation")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(OUTPUTS_DIR / filename, dpi=160)
        plt.close(figure)


def promote_best_model() -> Path | None:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Best-model checkpoint was not created: {CHECKPOINT_PATH}"
        )
    candidate = tf.keras.models.load_model(CHECKPOINT_PATH)
    if candidate.input_shape != (None, IMAGE_SIZE[0], IMAGE_SIZE[1], 3):
        raise ValueError(f"Unexpected checkpoint input shape: {candidate.input_shape}")
    if candidate.output_shape != (None, len(CLASS_NAMES)):
        raise ValueError(f"Unexpected checkpoint output shape: {candidate.output_shape}")

    backup_path = None
    if MODEL_PATH.is_file():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = MODEL_DIR / f"brain_mri_model_backup_{timestamp}.keras"
        shutil.copy2(MODEL_PATH, backup_path)

    class_names_temp = CLASS_NAMES_PATH.with_suffix(".json.tmp")
    class_names_temp.write_text(json.dumps(CLASS_NAMES, indent=2), encoding="utf-8")
    os.replace(class_names_temp, CLASS_NAMES_PATH)
    os.replace(CHECKPOINT_PATH, MODEL_PATH)
    return backup_path


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    records, counts, errors = scan_dataset(DATASET_DIR)
    splits = create_stratified_group_splits(records, seed=SEED)
    split_summary = summarize_splits(splits)
    duplicates, _ = find_duplicate_groups(records)
    print(f"Dataset images: {len(records):,}")
    print(f"Exact duplicate-content groups kept within a single split: {len(duplicates):,}")
    print(f"Unreadable images skipped: {len(errors):,}")
    print(f"Class order: {CLASS_NAMES}")
    print(f"Per-class dataset counts: {counts}")
    for split_name, summary in split_summary.items():
        print(
            f"{split_name.title()} split: {summary['samples']:,} "
            f"({summary['percentage']:.2f}%) {summary['classes']}"
        )
    save_split_manifest(splits, split_summary)

    training_data = build_dataset(
        splits["train"],
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    validation_data = build_dataset(
        splits["validation"],
        batch_size=BATCH_SIZE,
    )

    model = build_model()
    model.summary()
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=CHECKPOINT_PATH,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            OUTPUTS_DIR / "training_log.csv",
            append=False,
        ),
    ]

    print(
        "\nTraining custom CNN. The independent test split is not used by "
        "model.fit, callbacks, or checkpoint selection."
    )
    training_history = model.fit(
        training_data,
        validation_data=validation_data,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=2,
    )
    saved_history = save_history(training_history)
    save_training_plots(saved_history)
    backup_path = promote_best_model()

    print(f"\nBest validation-loss epoch: {saved_history['best_epoch']}")
    print(f"Best epoch metrics: {saved_history['best_metrics']}")
    print(f"Best model saved to: {MODEL_PATH}")
    print(f"Class order saved to: {CLASS_NAMES_PATH}")
    if backup_path is not None:
        print(f"Previous model preserved at: {backup_path}")
    print(f"Training history: {OUTPUTS_DIR / 'training_history.json'}")
    print(f"Training log: {OUTPUTS_DIR / 'training_log.csv'}")
    print(
        f"Stopped after {saved_history['epochs_completed']} epoch(s); "
        f"maximum was {EPOCHS}. Increase EPOCHS or patience only if training "
        "and validation curves show that further training is appropriate."
    )


if __name__ == "__main__":
    main()
