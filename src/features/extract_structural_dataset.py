
"""
Chinese Painting Aesthetic Classification

Phase 04: Training Dataset Structural Feature Extraction (F03)

Purpose:
    Extract 34,610 mask-aware structural descriptors from all
    395 preprocessed training paintings.

Feature groups:
    1. HOG: 34,596 descriptors
    2. Edge density: 1 descriptor
    3. Gradient statistics: 13 descriptors

Input:
    datasets/processed/metadata/train_preprocessing_metadata.csv

Output:
    outputs/features/structural/train_structural_features.csv
    outputs/features/structural/train_structural_feature_schema.json
    outputs/metrics/structural_feature_extraction_summary.json
    outputs/metrics/structural_feature_extraction_failures.csv

Important:
    Only training images are accessed.
    Original preprocessing SHA256 hashes are verified.
    The held-out test dataset is never accessed.
    CSV output is written incrementally to control memory usage.
"""

from pathlib import Path
import csv
import hashlib
import json
import time

import numpy as np
import pandas as pd
from PIL import Image

from src.features.structural_features import (
    StructuralFeatureExtractor
)


# =====================================================
# SECTION 01: PROJECT PATHS AND CONSTANTS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_METADATA = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "metadata"
    / "train_preprocessing_metadata.csv"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "features"
    / "structural"
)

METRICS_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
)

CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "feature_config.yaml"
)

EXPECTED_SAMPLES = 395

EXPECTED_FEATURES = 34610

EXPECTED_RESOLUTION = (512, 512)

HOG_FEATURES = 34596

EDGE_FEATURES = 1

GRADIENT_FEATURES = 13

METADATA_COLUMNS = [
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
    "extraction_time_ms",
]


# =====================================================
# SECTION 02: SHA256 UTILITIES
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


def resolve_project_path(relative_path):
    """Resolve a metadata path safely inside the project."""

    path = Path(str(relative_path))

    if path.is_absolute():

        raise ValueError(
            f"Absolute paths are not permitted: {relative_path}"
        )

    resolved = (
        PROJECT_ROOT / path
    ).resolve()

    if not resolved.is_relative_to(
        PROJECT_ROOT.resolve()
    ):

        raise ValueError(
            f"Path escapes project directory: {relative_path}"
        )

    return resolved


def verify_file_hash(file_path, expected_hash):
    """Verify a file against its recorded SHA256 hash."""

    if not expected_hash:

        raise ValueError(
            f"Missing SHA256 hash: {file_path}"
        )

    actual_hash = calculate_sha256(file_path)

    if actual_hash.lower() != str(
        expected_hash
    ).lower():

        raise ValueError(
            f"SHA256 mismatch: {file_path}"
        )

    return actual_hash


# =====================================================
# SECTION 03: TRAINING METADATA VALIDATION
# =====================================================

def load_training_metadata():
    """
    Load and validate training preprocessing metadata.

    Only the training metadata file is accessed.
    """

    if not INPUT_METADATA.is_file():

        raise FileNotFoundError(INPUT_METADATA)

    metadata = pd.read_csv(
        INPUT_METADATA,
        dtype={"sample_id": str}
    )

    required_columns = [
        "sample_id",
        "filename",
        "class_name",
        "split",
        "status",
        "grayscale_path",
        "mask_path",
        "grayscale_sha256",
        "mask_sha256",
        "original_sha256",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing metadata columns: {missing_columns}"
        )

    if len(metadata) != EXPECTED_SAMPLES:

        raise ValueError(
            f"Expected {EXPECTED_SAMPLES} records; "
            f"found {len(metadata)}."
        )

    if metadata["sample_id"].duplicated().any():

        raise ValueError(
            "Duplicate sample IDs detected."
        )

    if metadata["split"].ne("train").any():

        raise ValueError(
            "Non-training records detected."
        )

    if metadata["status"].ne("success").any():

        raise ValueError(
            "Unsuccessful preprocessing records detected."
        )

    # Validate required original image fingerprints.
    if metadata["original_sha256"].isna().any():

        raise ValueError(
            "Missing original image SHA256 fingerprints."
        )

    # Preserve deterministic sample ordering.
    metadata = metadata.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    return metadata


# =====================================================
# SECTION 04: PREPROCESSED IMAGE LOADING
# =====================================================

def load_preprocessed_images(row):
    """
    Load grayscale painting and binary mask.

    Verify both files using their recorded SHA256 hashes.
    """

    # Resolve grayscale and mask paths.
    grayscale_path = resolve_project_path(
        row["grayscale_path"]
    )

    mask_path = resolve_project_path(
        row["mask_path"]
    )

    # Verify file availability.
    for path in [grayscale_path, mask_path]:

        if not path.is_file():

            raise FileNotFoundError(path)

    # Verify grayscale image integrity.
    verify_file_hash(
        grayscale_path,
        row["grayscale_sha256"]
    )

    # Verify mask integrity.
    verify_file_hash(
        mask_path,
        row["mask_sha256"]
    )

    # Load grayscale representation.
    with Image.open(grayscale_path) as image:

        grayscale = np.asarray(
            image.convert("L"),
            dtype=np.uint8
        )

    # Load binary valid-pixel mask.
    with Image.open(mask_path) as image:

        mask = np.asarray(
            image.convert("L"),
            dtype=np.uint8
        )

    # Validate production dimensions.
    if grayscale.shape != EXPECTED_RESOLUTION:

        raise ValueError(
            f"Invalid grayscale dimensions: {grayscale.shape}"
        )

    if mask.shape != EXPECTED_RESOLUTION:

        raise ValueError(
            f"Invalid mask dimensions: {mask.shape}"
        )

    # Validate binary mask encoding.
    if not np.isin(mask, [0, 1]).all():

        raise ValueError(
            "Mask contains unexpected values."
        )

    if not np.any(mask == 1):

        raise ValueError(
            "Mask contains no valid painting pixels."
        )

    return grayscale, mask


# =====================================================
# SECTION 05: FEATURE EXTRACTION
# =====================================================

def extract_training_features(metadata, extractor):
    """
    Extract 34,610 structural descriptors per painting.

    Failed records are recorded separately.

    Successful records are written incrementally to a
    temporary CSV file to control memory consumption.
    """

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    feature_names = extractor.feature_names

    if len(feature_names) != EXPECTED_FEATURES:

        raise ValueError(
            f"Expected {EXPECTED_FEATURES} feature names; "
            f"found {len(feature_names)}."
        )

    if len(set(feature_names)) != EXPECTED_FEATURES:

        raise ValueError(
            "Duplicate structural feature names detected."
        )

    # Prepare feature matrix paths.
    feature_path = (
        OUTPUT_DIRECTORY
        / "train_structural_features.csv"
    )

    temporary_path = (
        OUTPUT_DIRECTORY
        / "train_structural_features.tmp.csv"
    )

    # Define CSV columns.
    expected_columns = (
        METADATA_COLUMNS
        + feature_names
    )

    # Initialize extraction tracking.
    failure_records = []

    extraction_times = []

    successful = 0

    start_time = time.perf_counter()

    total = len(metadata)

    try:

        # Open a temporary CSV file.
        with temporary_path.open(
            "w",
            encoding="utf-8",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=expected_columns
            )

            # Write the CSV header.
            writer.writeheader()

            # Process each training painting.
            for index, row in metadata.iterrows():

                sample_id = row["sample_id"]

                filename = row["filename"]

                class_name = row["class_name"]

                sample_start = time.perf_counter()

                try:

                    # Load and verify preprocessed images.
                    grayscale, mask = load_preprocessed_images(
                        row
                    )

                    # Extract structural descriptors.
                    features = extractor.extract(
                        grayscale,
                        mask
                    )

                    # Validate feature dimensions.
                    if features.shape != (EXPECTED_FEATURES,):

                        raise ValueError(
                            f"Unexpected feature dimensions: "
                            f"{features.shape}"
                        )

                    # Reject invalid numerical values.
                    if not np.isfinite(features).all():

                        raise ValueError(
                            "Non-finite feature values detected."
                        )

                    # Calculate extraction duration.
                    extraction_time_ms = (
                        time.perf_counter() - sample_start
                    ) * 1000

                    # Prepare sample metadata.
                    record = {
                        "sample_id": sample_id,
                        "filename": filename,
                        "class_name": class_name,
                        "split": "train",
                        "original_sha256": row["original_sha256"],
                        "extraction_time_ms": (
                            f"{extraction_time_ms:.12g}"
                        ),
                    }

                    # Add numerical feature values.
                    for feature_name, feature_value in zip(
                        feature_names,
                        features
                    ):

                        record[feature_name] = (
                            f"{float(feature_value):.12g}"
                        )

                    # Write one complete sample.
                    writer.writerow(record)

                    # Track successful extraction.
                    successful += 1

                    extraction_times.append(
                        extraction_time_ms
                    )

                    print(
                        f"[{index + 1:03d}/{total:03d}] "
                        f"{sample_id} | {class_name} | SUCCESS"
                    )

                    # Release image arrays before next sample.
                    del grayscale, mask, features, record

                except Exception as error:

                    failure_records.append({
                        "sample_id": sample_id,
                        "filename": filename,
                        "class_name": class_name,
                        "split": "train",
                        "error": str(error),
                    })

                    print(
                        f"[{index + 1:03d}/{total:03d}] "
                        f"{sample_id} | FAILED: {error}"
                    )

        elapsed_seconds = (
            time.perf_counter() - start_time
        )

                # Publish only a completely successful feature matrix.
        if (
            successful == EXPECTED_SAMPLES
            and len(failure_records) == 0
        ):

            temporary_path.replace(feature_path)

        # Otherwise retain the temporary file temporarily.
        # Section 07 will save failure records and summary,
        # then remove the incomplete output.
    except Exception:

        # Remove incomplete temporary output.
        if temporary_path.exists():

            temporary_path.unlink()

        raise

    return (
        feature_path,
        failure_records,
        extraction_times,
        elapsed_seconds
    )


# =====================================================
# SECTION 06: FEATURE SCHEMA GENERATION
# =====================================================

def generate_feature_schema(extractor):
    """Generate a machine-readable structural feature schema."""

    schema = {
        "experiment": "F03",
        "dataset": "CUC-2019",
        "feature_family": "Structural",
        "expected_samples": EXPECTED_SAMPLES,
        "expected_features": EXPECTED_FEATURES,
        "metadata_columns": METADATA_COLUMNS,
        "total_columns": (
            len(METADATA_COLUMNS)
            + EXPECTED_FEATURES
        ),
        "feature_groups": {
            "HOG": {
                "feature_count": HOG_FEATURES,
                "orientations": extractor.orientations,
                "pixels_per_cell": list(
                    extractor.pixels_per_cell
                ),
                "cells_per_block": list(
                    extractor.cells_per_block
                ),
                "descriptor_shape": list(
                    extractor.hog_shape
                ),
                "block_norm": "L2-Hys",
                "masking_policy": (
                    "Retain only completely valid HOG blocks"
                ),
            },
            "Edge_Density": {
                "feature_count": EDGE_FEATURES,
                "algorithm": "Canny",
                "lower_threshold": (
                    extractor.canny_lower_threshold
                ),
                "upper_threshold": (
                    extractor.canny_upper_threshold
                ),
                "masking_policy": (
                    "Exclude invalid padding and boundary pixels"
                ),
            },
            "Gradient_Statistics": {
                "feature_count": GRADIENT_FEATURES,
                "gradient_operator": "Sobel",
                "magnitude_statistics": [
                    "mean",
                    "standard_deviation",
                    "median",
                    "90th_percentile",
                ],
                "orientation_bins": (
                    extractor.orientation_bins
                ),
                "orientation_range_radians": [
                    0,
                    float(np.pi),
                ],
                "histogram_weighting": (
                    "Gradient magnitude"
                ),
                "histogram_normalization": (
                    "Sum equals one when gradient magnitude is nonzero"
                ),
            },
        },
        "feature_names": extractor.feature_names,
        "data_type": "float64",
        "image_resolution": list(EXPECTED_RESOLUTION),
        "padding_policy": "Exclude artificial padding",
        "dataset_partition": "train",
    }

    return schema


# =====================================================
# SECTION 07: SAVE EXTRACTION OUTPUTS
# =====================================================

def save_feature_outputs(
    feature_path,
    failure_records,
    extraction_times,
    elapsed_seconds,
    metadata,
    extractor
):
    """Validate and save the feature schema and reports."""

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    METRICS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    schema_path = (
        OUTPUT_DIRECTORY
        / "train_structural_feature_schema.json"
    )

    summary_path = (
        METRICS_DIRECTORY
        / "structural_feature_extraction_summary.json"
    )

    failure_path = (
        METRICS_DIRECTORY
        / "structural_feature_extraction_failures.csv"
    )

    # Save failure records.
    failure_columns = [
        "sample_id",
        "filename",
        "class_name",
        "split",
        "error",
    ]

    failure_df = pd.DataFrame(
        failure_records,
        columns=failure_columns
    )

    failure_df.to_csv(
        failure_path,
        index=False
    )

    successful = EXPECTED_SAMPLES - len(failure_records)

    failed = len(failure_records)

    # Calculate deterministic class distribution.
    class_distribution = (
        metadata["class_name"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    # Generate extraction summary.
    summary = {
        "experiment": "F03",
        "feature_family": "Structural",
        "dataset": "CUC-2019",
        "split": "train",
        "expected_images": EXPECTED_SAMPLES,
        "successful_images": successful,
        "failed_images": failed,
        "success_percentage": (
            successful / EXPECTED_SAMPLES * 100
        ),
        "expected_features_per_image": EXPECTED_FEATURES,
        "hog_features": HOG_FEATURES,
        "edge_density_features": EDGE_FEATURES,
        "gradient_statistics_features": GRADIENT_FEATURES,
        "total_feature_columns": (
            len(METADATA_COLUMNS)
            + EXPECTED_FEATURES
        ),
        "mean_extraction_time_ms": (
            float(np.mean(extraction_times))
            if extraction_times else None
        ),
        "elapsed_seconds": elapsed_seconds,
        "class_distribution": class_distribution,
        "feature_config_sha256": calculate_sha256(
            CONFIG_PATH
        ),
        "training_metadata_sha256": calculate_sha256(
            INPUT_METADATA
        ),
        "status": (
            "completed"
            if successful == EXPECTED_SAMPLES and failed == 0
            else "failed"
        ),
    }

    # Save initial summary.
    with summary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Do not publish incomplete feature matrices.
    if (
        failed != 0
        or successful != EXPECTED_SAMPLES
        or not feature_path.is_file()
    ):

        if feature_path.exists():

            feature_path.unlink()

        raise RuntimeError(
            "Structural extraction incomplete. "
            "Review failure CSV and summary JSON."
        )

    # Load the completed matrix for final validation.
    # Only one DataFrame is loaded at this stage.
    feature_df = pd.read_csv(
        feature_path,
        dtype={
            "sample_id": str,
            "filename": str,
            "class_name": str,
            "split": str,
            "original_sha256": str,
        }
    )

    expected_columns = (
        METADATA_COLUMNS
        + extractor.feature_names
    )

    # Verify matrix dimensions.
    if feature_df.shape != (
        EXPECTED_SAMPLES,
        len(expected_columns)
    ):

        raise ValueError(
            f"Unexpected feature matrix shape: "
            f"{feature_df.shape}"
        )

    # Verify column ordering.
    if list(feature_df.columns) != expected_columns:

        raise ValueError(
            "Feature matrix column ordering mismatch."
        )

    # Verify sample uniqueness.
    if feature_df["sample_id"].nunique() != EXPECTED_SAMPLES:

        raise ValueError(
            "Duplicate sample IDs detected."
        )

    # Verify training partition.
    if feature_df["split"].ne("train").any():

        raise ValueError(
            "Non-training records found in feature matrix."
        )

    # Verify missing values.
    if feature_df.isnull().sum().sum() != 0:

        raise ValueError(
            "Missing values detected in feature matrix."
        )

    # Validate numerical descriptors.
    numerical_features = feature_df[
        extractor.feature_names
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(numerical_features).all():

        raise ValueError(
            "Non-finite structural features detected."
        )

    # Verify edge density values.
    edge_values = feature_df[
        "edge_density"
    ].to_numpy(dtype=np.float64)

    if np.any(edge_values < 0) or np.any(edge_values > 1):

        raise ValueError(
            "Edge density values outside [0, 1]."
        )

    # Verify gradient orientation histograms.
    orientation_columns = [
        name
        for name in extractor.feature_names
        if name.startswith("gradient_orientation_hist_")
    ]

    orientation_sums = feature_df[
        orientation_columns
    ].sum(axis=1).to_numpy(dtype=np.float64)

    # Zero-gradient images can legitimately have zero histograms.
    if not np.all(
        np.isclose(orientation_sums, 1.0, atol=1e-6)
        | np.isclose(orientation_sums, 0.0, atol=1e-6)
    ):

        raise ValueError(
            "Gradient orientation histogram normalization failed."
        )

    # Generate the structural feature schema.
    schema = generate_feature_schema(
        extractor
    )

    with schema_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            schema,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Add output integrity fingerprints.
    summary["feature_matrix_sha256"] = (
        calculate_sha256(feature_path)
    )

    summary["feature_schema_sha256"] = (
        calculate_sha256(schema_path)
    )

    # Save final extraction summary.
    with summary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    return summary

    if (
        failed != 0
        or successful != EXPECTED_SAMPLES
        or not feature_path.is_file()
    ):

        # Remove incomplete temporary output.
        if feature_path.exists():
            feature_path.unlink()

        # Remove any previously published matrix to avoid
        # accidentally treating an older result as current.
        published_path = (
            OUTPUT_DIRECTORY
            / "train_structural_features.csv"
        )

        if published_path.exists():
            published_path.unlink()

        raise RuntimeError(
            "Structural extraction incomplete. "
            "Review failure CSV and summary JSON."
        )

# =====================================================
# SECTION 08: MAIN EXECUTION
# =====================================================

def main():
    """Execute the complete F03 training extraction pipeline."""

    print("=" * 65)
    print("STRUCTURAL FEATURE EXTRACTION: F03")
    print("=" * 65)

    # Load and validate training metadata.
    metadata = load_training_metadata()

    print(
        f"Training paintings: {len(metadata)}"
    )

    # Initialize the production structural extractor.
    extractor = StructuralFeatureExtractor(
        CONFIG_PATH
    )

    print(
        f"HOG features: {HOG_FEATURES}"
    )

    print(
        f"Edge density features: {EDGE_FEATURES}"
    )

    print(
        f"Gradient statistics: {GRADIENT_FEATURES}"
    )

    print(
        f"Total structural features: "
        f"{len(extractor.feature_names)}"
    )

    # Extract training structural features.
    (
        feature_path,
        failure_records,
        extraction_times,
        elapsed_seconds
    ) = extract_training_features(
        metadata,
        extractor
    )

    # Save and validate extraction outputs.
    summary = save_feature_outputs(
        feature_path,
        failure_records,
        extraction_times,
        elapsed_seconds,
        metadata,
        extractor
    )

    print("\n" + "=" * 65)
    print("F03 EXTRACTION SUMMARY")
    print("=" * 65)

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nF03 STRUCTURAL FEATURE EXTRACTION: PASSED")


# =====================================================
# SECTION 09: SCRIPT ENTRY POINT
# =====================================================

if __name__ == "__main__":

    main()
