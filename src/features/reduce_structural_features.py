
"""
Chinese Painting Aesthetic Classification

Phase 04: F06 Structural Feature Dimensionality Reduction

Purpose:
    Reduce 34,596 HOG descriptors to 100 PCA components.
    Preserve edge density and 13 gradient statistics.

Input:
    outputs/features/structural/train_structural_features.csv

Output:
    outputs/features/structural_reduced/
        train_structural_reduced_features.csv
        train_structural_reduced_feature_schema.json

    outputs/metrics/
        structural_pca_summary.json

Important:
    Only training features are accessed.
    The held-out test dataset is never accessed.
    PCA is fitted exclusively on the training partition.
"""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA


# =====================================================
# SECTION 01: PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "features"
    / "structural"
    / "train_structural_features.csv"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "features"
    / "structural_reduced"
)

METRICS_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
)

EXPECTED_SAMPLES = 395
EXPECTED_HOG_FEATURES = 34596
PCA_COMPONENTS = 100
RANDOM_STATE = 42

METADATA_COLUMNS = [
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
    "extraction_time_ms",
]

# =====================================================
# SECTION 02: INTEGRITY UTILITIES
# =====================================================

def calculate_sha256(file_path):
    """Calculate the SHA256 fingerprint of a file."""

    digest = hashlib.sha256()

    with Path(file_path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# =====================================================
# SECTION 03: LOAD AND VALIDATE TRAINING FEATURES
# =====================================================

def load_training_features():
    """
    Load and validate the F03 structural feature matrix.

    No testing partition is accessed.
    """

    if not INPUT_PATH.is_file():
        raise FileNotFoundError(INPUT_PATH)

    dataframe = pd.read_csv(
        INPUT_PATH,
        dtype={"sample_id": str}
    )

    # Verify required metadata columns.
    missing_metadata = [
        column
        for column in METADATA_COLUMNS
        if column not in dataframe.columns
    ]

    if missing_metadata:
        raise ValueError(
            f"Missing metadata columns: {missing_metadata}"
        )

    # Verify sample count and identities.
    if len(dataframe) != EXPECTED_SAMPLES:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLES} samples; "
            f"found {len(dataframe)}."
        )

    if dataframe["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs detected.")

    # Verify training partition.
    if not dataframe["split"].eq("train").all():
        raise ValueError("Non-training samples detected.")

    # Identify numerical feature columns.
    feature_columns = [
        column
        for column in dataframe.columns
        if column not in METADATA_COLUMNS
    ]

    hog_columns = [
        column
        for column in feature_columns
        if column.startswith("hog_")
    ]

    edge_columns = [
        column
        for column in feature_columns
        if column == "edge_density"
    ]

    gradient_columns = [
        column
        for column in feature_columns
        if column.startswith("gradient_")
    ]

    # Validate feature dimensions.
    if len(hog_columns) != EXPECTED_HOG_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_HOG_FEATURES} HOG features; "
            f"found {len(hog_columns)}."
        )

    if len(edge_columns) != 1:
        raise ValueError("Expected one edge-density feature.")

    if len(gradient_columns) != 13:
        raise ValueError(
            "Expected 13 gradient statistics."
        )

    if len(feature_columns) != 34610:
        raise ValueError(
            "Unexpected structural feature dimensions."
        )

    return (
        dataframe,
        hog_columns,
        edge_columns,
        gradient_columns,
    )


# =====================================================
# SECTION 04: PCA DIMENSIONALITY REDUCTION
# =====================================================

def reduce_hog_features(dataframe, hog_columns):
    """
    Reduce HOG descriptors using randomized PCA.

    PCA is fitted only on the available training samples.
    """

    # Extract HOG numerical matrix.
    hog_matrix = dataframe[
        hog_columns
    ].to_numpy(dtype=np.float64)

    # Validate numerical values.
    if not np.isfinite(hog_matrix).all():
        raise ValueError("Invalid HOG values detected.")

    # Initialize reproducible PCA.
    pca = PCA(
        n_components=PCA_COMPONENTS,
        svd_solver="randomized",
        random_state=RANDOM_STATE,
        n_oversamples=10,
        iterated_power=3,
    )

    start_time = time.perf_counter()

    # Fit PCA and transform training features.
    reduced_matrix = pca.fit_transform(
        hog_matrix
    )

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    # Validate PCA output.
    if reduced_matrix.shape != (
        EXPECTED_SAMPLES,
        PCA_COMPONENTS
    ):
        raise ValueError(
            f"Unexpected PCA dimensions: "
            f"{reduced_matrix.shape}"
        )

    if not np.isfinite(reduced_matrix).all():
        raise ValueError(
            "Non-finite PCA values detected."
        )

    explained_variance = float(
        pca.explained_variance_ratio_.sum()
    )

    return (
        reduced_matrix,
        explained_variance,
        elapsed_seconds,
        pca,
    )


# =====================================================
# SECTION 05: BUILD REDUCED FEATURE MATRIX
# =====================================================


def build_reduced_matrix(
    dataframe,
    hog_matrix,
    edge_columns,
    gradient_columns,
):
    """
    Combine PCA components with original descriptors.

    Construct all feature groups separately and concatenate
    them once to avoid DataFrame fragmentation.
    """

    # Preserve original sample metadata.
    metadata = dataframe[
        METADATA_COLUMNS
    ].copy()

    # Generate deterministic PCA feature names.
    pca_columns = [
        f"pca_component_{index + 1:03d}"
        for index in range(PCA_COMPONENTS)
    ]

    # Construct the complete PCA feature DataFrame.
    pca_dataframe = pd.DataFrame(
        hog_matrix,
        columns=pca_columns,
        index=dataframe.index,
    )

    # Preserve edge density and gradient descriptors.
    retained_columns = (
        edge_columns + gradient_columns
    )

    retained_dataframe = dataframe[
        retained_columns
    ].copy()

    # Concatenate all groups in one operation.
    result = pd.concat(
        [
            metadata,
            pca_dataframe,
            retained_dataframe,
        ],
        axis=1,
    )

    # Return a consolidated feature matrix.
    return result.copy()


# =====================================================
# SECTION 06: GENERATE FEATURE SCHEMA
# =====================================================

def generate_schema(
    explained_variance,
    source_hash,
):
    """Generate machine-readable PCA feature metadata."""

    return {
        "experiment": "F06",
        "feature_family": "Reduced Structural",
        "dataset": "CUC-2019",
        "partition": "train",
        "expected_samples": EXPECTED_SAMPLES,
        "original_hog_features": EXPECTED_HOG_FEATURES,
        "pca_components": PCA_COMPONENTS,
        "retained_edge_density_features": 1,
        "retained_gradient_features": 13,
        "total_reduced_features": 114,
        "total_output_columns": 120,
        "pca_method": "Randomized PCA",
        "random_state": RANDOM_STATE,
        "explained_variance_ratio": explained_variance,
        "metadata_columns": METADATA_COLUMNS,
        "source_feature_matrix_sha256": source_hash,
        "test_partition_accessed": False,
    }


# =====================================================
# SECTION 07: MAIN EXECUTION
# =====================================================

def main():

    print("=" * 65)
    print("F06 STRUCTURAL FEATURE DIMENSIONALITY REDUCTION")
    print("=" * 65)

    start_time = time.perf_counter()

    # Load and validate original structural features.
    (
        dataframe,
        hog_columns,
        edge_columns,
        gradient_columns,
    ) = load_training_features()

    print("Training samples:", len(dataframe))
    print("Original HOG features:", len(hog_columns))

    # Calculate source integrity fingerprint.
    source_hash = calculate_sha256(INPUT_PATH)

    # Apply PCA to HOG descriptors.
    (
        reduced_hog,
        explained_variance,
        pca_seconds,
        pca,
    ) = reduce_hog_features(
        dataframe,
        hog_columns,
    )

    # Build final reduced feature representation.
    result = build_reduced_matrix(
        dataframe,
        reduced_hog,
        edge_columns,
        gradient_columns,
    )

    # Validate final matrix.
    numerical_columns = [
        column
        for column in result.columns
        if column not in METADATA_COLUMNS
    ]

    numerical_matrix = result[
        numerical_columns
    ].to_numpy(dtype=np.float64)

    if result.shape != (395, 120):
        raise ValueError(
            f"Unexpected output shape: {result.shape}"
        )

    if not np.isfinite(numerical_matrix).all():
        raise ValueError(
            "Invalid reduced feature values detected."
        )

    if result["sample_id"].nunique() != EXPECTED_SAMPLES:
        raise ValueError(
            "Sample identity validation failed."
        )

    if not result["split"].eq("train").all():
        raise ValueError(
            "Training partition validation failed."
        )

    # Create output directories.
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    METRICS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    # Define output paths.
    feature_path = (
        OUTPUT_DIRECTORY
        / "train_structural_reduced_features.csv"
    )

    schema_path = (
        OUTPUT_DIRECTORY
        / "train_structural_reduced_feature_schema.json"
    )

    summary_path = (
        METRICS_DIRECTORY
        / "structural_pca_summary.json"
    )

    # Save reduced feature matrix.
    result.to_csv(
        feature_path,
        index=False,
        float_format="%.12g",
    )

    # Generate and save schema.
    schema = generate_schema(
        explained_variance,
        source_hash,
    )

    with schema_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            schema,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Calculate output integrity hashes.
    feature_hash = calculate_sha256(feature_path)
    schema_hash = calculate_sha256(schema_path)

    total_seconds = (
        time.perf_counter() - start_time
    )

    # Generate extraction summary.
    summary = {
        "experiment": "F06",
        "status": "completed",
        "dataset": "CUC-2019",
        "partition": "train",
        "samples": EXPECTED_SAMPLES,
        "original_hog_features": EXPECTED_HOG_FEATURES,
        "reduced_hog_features": PCA_COMPONENTS,
        "retained_edge_density": 1,
        "retained_gradient_features": 13,
        "total_reduced_features": 114,
        "total_output_columns": 120,
        "explained_variance_ratio": explained_variance,
        "pca_execution_seconds": pca_seconds,
        "total_execution_seconds": total_seconds,
        "random_state": RANDOM_STATE,
        "source_matrix_sha256": source_hash,
        "feature_matrix_sha256": feature_hash,
        "feature_schema_sha256": schema_hash,
        "test_partition_accessed": False,
    }

    with summary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n========== F06 RESULTS ==========")

    print("Output shape:", result.shape)
    print("Reduced HOG features:", PCA_COMPONENTS)
    print("Retained edge density:", len(edge_columns))
    print("Retained gradient features:", len(gradient_columns))

    print(
        "Explained variance ratio:",
        f"{explained_variance:.6f}"
    )

    print(
        "Explained variance percentage:",
        f"{explained_variance * 100:.2f}%"
    )

    print(
        "PCA execution time:",
        f"{pca_seconds:.2f} seconds"
    )

    print(
        "Total execution time:",
        f"{total_seconds:.2f} seconds"
    )

    print("\nF06 STRUCTURAL PCA EXTRACTION: PASSED")


if __name__ == "__main__":
    main()
