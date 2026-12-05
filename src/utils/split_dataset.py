
"""
Chinese Painting Aesthetic Classification

Phase 02: Reproducible Stratified Dataset Splitting

Purpose:
    1. Verify the frozen dataset manifest.
    2. Generate stratified training and testing subsets.
    3. Assign five cross-validation folds.
    4. Prevent known duplicate leakage.
    5. Record reproducibility fingerprints.
"""

# Import standard Python libraries.
from pathlib import Path
import hashlib
import json

# Import data management libraries.
import pandas as pd
import yaml

# Import machine learning splitting algorithms.
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold
)

# Import visualization library.
import matplotlib.pyplot as plt


# =====================================================
# SECTION 01: PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"

METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

MANIFEST_PATH = PROCESSED_DIR / "dataset_manifest.csv"

SUMMARY_PATH = (
    METRICS_DIR / "dataset_manifest_summary.json"
)

EXCLUSIONS_PATH = (
    METRICS_DIR / "dataset_exclusions.csv"
)

# Freeze the verified dataset fingerprint.
EXPECTED_MANIFEST_SHA256 = (
    "6d622e262728566aae5209ea744ce01d383"
    "f5e1e73a4b99fba5ad6ca7fe5516d"
)

# Experimental parameters.
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

CLASS_ORDER = [
    "Majestic",
    "Tranquil",
    "Vibrant",
    "Elegant",
    "Desolate"
]


# =====================================================
# SECTION 02: FILE FINGERPRINT
# =====================================================

def calculate_sha256(file_path):
    """Calculate the SHA-256 fingerprint of a file."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(
            lambda: file.read(65536), b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


# =====================================================
# SECTION 03: LOAD VERIFIED MANIFEST
# =====================================================

def load_manifest():
    """Load and verify the frozen dataset manifest."""

    with open(
        SUMMARY_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    actual_hash = calculate_sha256(MANIFEST_PATH)

    # Compare against both recorded fingerprints.
    assert actual_hash == EXPECTED_MANIFEST_SHA256

    assert actual_hash == summary["manifest_sha256"]

    manifest = pd.read_csv(
        MANIFEST_PATH,
        encoding="utf-8-sig"
    )

    assert len(manifest) == 494

    assert manifest["sample_id"].is_unique

    assert manifest["sha256"].is_unique

    assert manifest["relative_path"].is_unique

    print("Frozen manifest verification: PASSED")

    return manifest


# =====================================================
# SECTION 04: STRATIFIED DATASET SPLITTING
# =====================================================

def split_dataset(manifest):
    """Generate stratified training and testing subsets."""

    train, test = train_test_split(
        manifest,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=manifest["class_name"],
        shuffle=True
    )

    train = train.copy()
    test = test.copy()

    # Assign subset identifiers.
    train["split"] = "train"
    test["split"] = "test"

    # Apply deterministic ordering.
    train = train.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    test = test.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    return train, test


# =====================================================
# SECTION 05: CROSS-VALIDATION FOLD ASSIGNMENT
# =====================================================

def assign_cv_folds(train, test):
    """Assign five stratified folds to training images."""

    train = train.copy()
    test = test.copy()

    # Initialize fold identifiers.
    train["cv_fold"] = -1
    test["cv_fold"] = -1

    # Configure stratified cross-validation.
    splitter = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Assign each training image to one validation fold.
    for fold_id, (_, validation_indices) in enumerate(
        splitter.split(train, train["class_name"]),
        start=1
    ):

        train.loc[
            validation_indices,
            "cv_fold"
        ] = fold_id

    # Every training image must belong to one fold.
    assert train["cv_fold"].between(
        1, CV_FOLDS
    ).all()

    # Testing images must not belong to CV folds.
    assert (test["cv_fold"] == -1).all()

    print("Cross-validation fold assignment: PASSED")

    return train, test


# =====================================================
# SECTION 06: DATA LEAKAGE VALIDATION
# =====================================================

def validate_splits(manifest, train, test):
    """Check subset integrity and known duplicate leakage."""

    assert len(train) == 395
    assert len(test) == 99

    assert len(train) + len(test) == len(manifest)

    # Check that sample IDs do not overlap.
    assert not (
        set(train["sample_id"])
        & set(test["sample_id"])
    )

    # Check that image paths do not overlap.
    assert not (
        set(train["relative_path"])
        & set(test["relative_path"])
    )

    # Check that exact image fingerprints do not overlap.
    assert not (
        set(train["sha256"])
        & set(test["sha256"])
    )

    # Verify complete manifest coverage.
    assert (
        set(train["sample_id"])
        | set(test["sample_id"])
    ) == set(manifest["sample_id"])

    # Verify that excluded duplicates are absent.
    exclusions = pd.read_csv(
        EXCLUSIONS_PATH,
        encoding="utf-8-sig"
    )

    excluded_paths = set(
        exclusions["excluded_path"]
    )

    assert not (
        excluded_paths
        & set(train["relative_path"])
    )

    assert not (
        excluded_paths
        & set(test["relative_path"])
    )

    # Verify all categories exist in both subsets.
    assert set(train["class_name"]) == set(CLASS_ORDER)

    assert set(test["class_name"]) == set(CLASS_ORDER)

    # Verify all categories exist in every CV fold.
    for fold_id in range(1, CV_FOLDS + 1):

        fold = train[
            train["cv_fold"] == fold_id
        ]

        assert set(fold["class_name"]) == set(CLASS_ORDER)

    print("Train-test overlap validation: PASSED")
    print("Known duplicate leakage validation: PASSED")
    print("Class coverage validation: PASSED")


# =====================================================
# SECTION 07: DISTRIBUTION ANALYSIS
# =====================================================

def calculate_distribution(manifest, train, test):
    """Calculate class counts for all dataset subsets."""

    distribution = pd.DataFrame({

        "total": manifest["class_name"].value_counts(),

        "train": train["class_name"].value_counts(),

        "test": test["class_name"].value_counts()

    }).reindex(CLASS_ORDER)

    distribution.index.name = "class_name"

    distribution["train_percentage"] = (
        distribution["train"]
        / distribution["total"] * 100
    ).round(2)

    distribution["test_percentage"] = (
        distribution["test"]
        / distribution["total"] * 100
    ).round(2)

    return distribution


# =====================================================
# SECTION 08: VISUALIZATION
# =====================================================

def generate_distribution_chart(distribution):
    """Generate a publication-ready dataset split chart."""

    ax = distribution[
        ["train", "test"]
    ].plot(
        kind="bar",
        figsize=(11, 6),
        color=["#4478AC", "#D6A354"],
        width=0.75
    )

    ax.set_title(
        "CUC-2019 Stratified Dataset Distribution"
    )

    ax.set_xlabel("Aesthetic Category")
    ax.set_ylabel("Number of Paintings")

    ax.legend([
        "Training Set",
        "Testing Set"
    ])

    # Display numerical counts above each bar.
    for container in ax.containers:

        ax.bar_label(
            container,
            padding=3
        )

    plt.xticks(rotation=0)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "dataset_split_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =====================================================
# SECTION 09: MAIN EXECUTION
# =====================================================

def main():
    """Execute the reproducible dataset splitting pipeline."""

    print("=" * 60)
    print("STRATIFIED DATASET SPLITTING")
    print("=" * 60)

    # Load the verified experimental dataset.
    manifest = load_manifest()

    # Generate training and testing subsets.
    train, test = split_dataset(manifest)

    # Assign fixed cross-validation folds.
    train, test = assign_cv_folds(train, test)

    # Validate subset integrity.
    validate_splits(manifest, train, test)

    # Calculate class distribution.
    distribution = calculate_distribution(
        manifest,
        train,
        test
    )

    # Define output file destinations.
    train_path = PROCESSED_DIR / "train_manifest.csv"

    test_path = PROCESSED_DIR / "test_manifest.csv"

    combined_path = PROCESSED_DIR / "split_manifest.csv"

    # Save training and testing manifests.
    train.to_csv(
        train_path,
        index=False,
        encoding="utf-8-sig"
    )

    test.to_csv(
        test_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Generate a combined experimental manifest.
    combined = pd.concat(
        [train, test],
        ignore_index=True
    ).sort_values("sample_id")

    combined.to_csv(
        combined_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Save class distribution statistics.
    distribution.to_csv(
        METRICS_DIR / "dataset_split_distribution.csv"
    )

    # Calculate cross-validation fold distribution.
    fold_distribution = pd.crosstab(
        train["cv_fold"],
        train["class_name"]
    ).reindex(columns=CLASS_ORDER)

    fold_distribution["total"] = (
        fold_distribution.sum(axis=1)
    )

    fold_distribution.to_csv(
        METRICS_DIR / "cv_fold_distribution.csv"
    )

    # Generate the visualization.
    generate_distribution_chart(distribution)

    # Record reproducibility fingerprints.
    summary = {
        "dataset": "CUC-2019",
        "total_images": len(manifest),
        "training_images": len(train),
        "testing_images": len(test),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "stratified": True,
        "cv_folds": CV_FOLDS,
        "sample_id_overlap": 0,
        "sha256_overlap": 0,
        "known_duplicate_leakage": 0,
        "manifest_sha256": calculate_sha256(
            MANIFEST_PATH
        ),
        "train_manifest_sha256": calculate_sha256(
            train_path
        ),
        "test_manifest_sha256": calculate_sha256(
            test_path
        ),
        "split_manifest_sha256": calculate_sha256(
            combined_path
        ),
    }

    # Save the splitting summary.
    with open(
        METRICS_DIR / "dataset_split_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    # Display experimental results.
    print("\n========== CLASS DISTRIBUTION ==========")

    print(distribution.to_string())

    print("\n========== CROSS-VALIDATION FOLDS ==========")

    print(fold_distribution.to_string())

    print("\n========== SPLIT SUMMARY ==========")

    print(json.dumps(summary, indent=4))

    print("\nDataset splitting completed successfully.")


if __name__ == "__main__":
    main()
