"""Validate MRI images and preview the reproducible train/validation/test split."""

from collections import Counter

from dataset_pipeline import (
    CLASS_NAMES,
    DATASET_DIR,
    SEED,
    create_stratified_group_splits,
    find_duplicate_groups,
    scan_dataset,
    summarize_splits,
)


def main() -> None:
    records, counts, errors = scan_dataset(DATASET_DIR)
    duplicates, cross_class_duplicates = find_duplicate_groups(records)
    if cross_class_duplicates:
        raise ValueError(
            "Identical images were found in different class folders. "
            "Resolve the labels before creating a leakage-free split."
        )

    splits = create_stratified_group_splits(records, seed=SEED)
    summary = summarize_splits(splits)

    print(f"Dataset: {DATASET_DIR}")
    print(f"Supported readable images: {len(records):,}")
    print(f"Exact duplicate-content groups: {len(duplicates):,}")
    print(f"Unreadable images skipped: {len(errors):,}")
    print(f"Random seed: {SEED}")
    print("\nClass-to-index mapping:")
    for class_index, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_index}: {class_name}")

    print("\nImage counts by class:")
    class_totals = Counter(record.class_name for record in records)
    for class_name in CLASS_NAMES:
        stats = counts[class_name]
        print(
            f"  {class_name}: {class_totals[class_name]:,} readable "
            f"({stats['unreadable_images']:,} unreadable)"
        )

    print("\nLeakage-resistant stratified split preview:")
    for split_name, split_stats in summary.items():
        class_counts = ", ".join(
            f"{name}={count:,}"
            for name, count in split_stats["classes"].items()
        )
        print(
            f"  {split_name}: {split_stats['samples']:,} "
            f"({split_stats['percentage']:.2f}%) | {class_counts}"
        )

    if errors:
        print("\nUnreadable file examples:")
        for path, error in errors[:20]:
            print(f"  {path}: {error}")
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20:,} more")

    print(
        "\nExact duplicate image hashes are grouped into a single split to "
        "prevent identical-file leakage."
    )


if __name__ == "__main__":
    main()
