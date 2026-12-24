"""Shared dataset validation and leakage-resistant split helpers."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any
import warnings

import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR.parent / "Dataset" / "Training"
CLASS_DIRECTORY_LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}
CLASS_NAMES = list(CLASS_DIRECTORY_LABELS.values())
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGE_SIZE = (224, 224)
SEED = 42


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    class_name: str
    class_index: int
    sha256: str


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_dataset(
    dataset_root: Path = DATASET_DIR,
) -> tuple[list[ImageRecord], dict[str, dict[str, int]], list[tuple[Path, str]]]:
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    records: list[ImageRecord] = []
    counts: dict[str, dict[str, int]] = {}
    errors: list[tuple[Path, str]] = []

    for class_index, (directory_name, class_name) in enumerate(
        CLASS_DIRECTORY_LABELS.items()
    ):
        class_dir = dataset_root / directory_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Required class directory is missing: {class_dir}"
            )

        supported_files = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        readable_count = 0
        for path in supported_files:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(path) as image:
                        image.verify()
                sha256 = _file_sha256(path)
            except (
                Image.DecompressionBombError,
                Image.DecompressionBombWarning,
                OSError,
                UnidentifiedImageError,
                ValueError,
            ) as error:
                errors.append((path, str(error)))
                continue

            records.append(
                ImageRecord(
                    path=path,
                    class_name=class_name,
                    class_index=class_index,
                    sha256=sha256,
                )
            )
            readable_count += 1

        counts[class_name] = {
            "supported_files": len(supported_files),
            "readable_images": readable_count,
            "unreadable_images": len(supported_files) - readable_count,
        }

    if not records:
        raise ValueError(f"No readable JPG, JPEG, or PNG images in {dataset_root}")

    present_classes = {record.class_name for record in records}
    missing_classes = set(CLASS_NAMES).difference(present_classes)
    if missing_classes:
        raise ValueError(
            "No readable images found for class(es): "
            + ", ".join(sorted(missing_classes))
        )
    return records, counts, errors


def find_duplicate_groups(
    records: list[ImageRecord],
) -> tuple[list[list[ImageRecord]], list[list[ImageRecord]]]:
    by_hash: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        by_hash[record.sha256].append(record)
    duplicates = [group for group in by_hash.values() if len(group) > 1]
    cross_class = [
        group for group in duplicates if len({record.class_name for record in group}) > 1
    ]
    return duplicates, cross_class


def create_stratified_group_splits(
    records: list[ImageRecord],
    seed: int = SEED,
) -> dict[str, list[ImageRecord]]:
    if len(records) < 40:
        raise ValueError("At least 40 readable images are required for stratified splits.")

    _, cross_class_duplicates = find_duplicate_groups(records)
    if cross_class_duplicates:
        examples = [
            ", ".join(sorted({record.class_name for record in group}))
            for group in cross_class_duplicates[:5]
        ]
        raise ValueError(
            "Identical image contents occur under different class labels. "
            "Resolve these mislabeled duplicates before training. Examples: "
            + "; ".join(examples)
        )

    labels = np.asarray([record.class_index for record in records], dtype=np.int64)
    groups = np.asarray([record.sha256 for record in records])
    all_indices = np.arange(len(records))

    test_splitter = StratifiedGroupKFold(
        n_splits=20, shuffle=True, random_state=seed
    )
    test_folds = list(test_splitter.split(all_indices, labels, groups))
    test_indices = np.concatenate(
        [fold_indices for _, fold_indices in test_folds[:3]]
    )
    remaining_indices = np.setdiff1d(all_indices, test_indices, assume_unique=True)

    validation_splitter = StratifiedGroupKFold(
        n_splits=6, shuffle=True, random_state=seed + 1
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        train_local, validation_local = next(
            validation_splitter.split(
                remaining_indices,
                labels[remaining_indices],
                groups[remaining_indices],
            )
        )

    splits = {
        "train": [records[index] for index in remaining_indices[train_local]],
        "validation": [
            records[index] for index in remaining_indices[validation_local]
        ],
        "test": [records[index] for index in test_indices],
    }

    split_hashes = {
        split_name: {record.sha256 for record in split_records}
        for split_name, split_records in splits.items()
    }
    if (
        split_hashes["train"] & split_hashes["validation"]
        or split_hashes["train"] & split_hashes["test"]
        or split_hashes["validation"] & split_hashes["test"]
    ):
        raise RuntimeError("Duplicate-image leakage detected between data splits.")

    for split_name, split_records in splits.items():
        present = {record.class_name for record in split_records}
        if present != set(CLASS_NAMES):
            raise ValueError(
                f"The {split_name} split is missing classes: "
                + ", ".join(sorted(set(CLASS_NAMES).difference(present)))
            )
    return splits


def summarize_splits(
    splits: dict[str, list[ImageRecord]],
) -> dict[str, Any]:
    total = sum(len(split_records) for split_records in splits.values())
    return {
        split_name: {
            "samples": len(split_records),
            "percentage": len(split_records) / total * 100,
            "classes": {
                class_name: sum(
                    1
                    for record in split_records
                    if record.class_name == class_name
                )
                for class_name in CLASS_NAMES
            },
        }
        for split_name, split_records in splits.items()
    }


def records_from_manifest(
    entries: list[dict[str, Any]],
    dataset_root: Path = DATASET_DIR,
) -> list[ImageRecord]:
    records = []
    for entry in entries:
        class_index = int(entry["class_index"])
        if class_index < 0 or class_index >= len(CLASS_NAMES):
            raise ValueError(f"Invalid class index in split manifest: {class_index}")
        path = (dataset_root / entry["relative_path"]).resolve()
        if not path.is_relative_to(dataset_root.resolve()):
            raise ValueError(f"Manifest image path escapes the dataset: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Image listed in split manifest is missing: {path}")
        actual_hash = _file_sha256(path)
        if actual_hash != entry["sha256"]:
            raise ValueError(f"Dataset image changed after splitting: {path}")
        records.append(
            ImageRecord(
                path=path,
                class_name=CLASS_NAMES[class_index],
                class_index=class_index,
                sha256=actual_hash,
            )
        )
    return records
