
"""
Chinese Painting Aesthetic Classification

Phase 04: Training Dataset Color Feature Extraction

Purpose:
    Extract 91 mask-aware color descriptors from all
    395 preprocessed training paintings.

Input:
    datasets/processed/metadata/train_preprocessing_metadata.csv

Output:
    outputs/features/color/train_color_features.csv
    outputs/features/color/train_color_feature_schema.json
    outputs/metrics/color_feature_extraction_summary.json
    outputs/metrics/color_feature_extraction_failures.csv

Important:
    The held-out test dataset is never accessed.
    Input file hashes are verified before extraction.
"""

from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

# Import the existing color feature extractor.
from src.features.color_features import ColorFeatureExtractor


# =====================================================
# SECTION 01: PROJECT PATHS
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
    / "color"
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

EXPECTED_FEATURES = 91

EXPECTED_RESOLUTION = (512, 512)


# =====================================================
# SECTION 02: FILE HASH VERIFICATION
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
    """Resolve a metadata path relative to the project root."""

    path = Path(str(relative_path))

    if path.is_absolute():
        raise ValueError(
            f"Absolute paths are not permitted: {relative_path}"
        )

    resolved = (PROJECT_ROOT / path).resolve()

    if not resolved.is_relative_to(PROJECT_ROOT.resolve()):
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

    if actual_hash.lower() != str(expected_hash).lower():
        raise ValueError(
            f"SHA256 mismatch: {file_path}"
        )

    return actual_hash


# =====================================================
# SECTION 03: PREPROCESSING METADATA VALIDATION
# =====================================================

def load_training_metadata():
    """
    Load and validate the frozen training metadata.

    Only the training preprocessing metadata is accessed.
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
        "rgb_path",
        "hsv_path",
        "mask_path",
        "rgb_sha256",
        "hsv_sha256",
        "mask_sha256",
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
        raise ValueError("Duplicate sample IDs detected.")

    if metadata["split"].ne("train").any():
        raise ValueError(
            "Non-training records found in training metadata."
        )

    if metadata["status"].ne("success").any():
        raise ValueError(
            "Unsuccessful preprocessing records detected."
        )

    metadata = metadata.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    return metadata


# =====================================================
# SECTION 04: PREPROCESSED IMAGE LOADING
# =====================================================

def load_preprocessed_images(row):
    """
    Load RGB, HSV and mask images from preprocessing outputs.

    Verify the recorded SHA256 hashes before loading.
    """

    # Resolve the three required file paths.
    rgb_path = resolve_project_path(row["rgb_path"])

    hsv_path = resolve_project_path(row["hsv_path"])

    mask_path = resolve_project_path(row["mask_path"])

    # Verify that all required files exist.
    for path in [rgb_path, hsv_path, mask_path]:

        if not path.is_file():
            raise FileNotFoundError(path)

    # Verify file integrity.
    verify_file_hash(
        rgb_path,
        row["rgb_sha256"]
    )

    verify_file_hash(
        hsv_path,
        row["hsv_sha256"]
    )

    verify_file_hash(
        mask_path,
        row["mask_sha256"]
    )

    # Load RGB representation.
    with Image.open(rgb_path) as image:

        rgb = np.asarray(
            image.convert("RGB"),
            dtype=np.uint8
        )

    # Load HSV representation.
    # Its three stored channels must be preserved.
    with Image.open(hsv_path) as image:

        hsv = np.asarray(
            image.convert("RGB"),
            dtype=np.uint8
        )

    # Load binary valid-pixel mask.
    with Image.open(mask_path) as image:

        mask = np.asarray(
            image.convert("L"),
            dtype=np.uint8
        )

    # Validate production dimensions.
    if rgb.shape != (512, 512, 3):
        raise ValueError(
            f"Invalid RGB dimensions: {rgb.shape}"
        )

    if hsv.shape != (512, 512, 3):
        raise ValueError(
            f"Invalid HSV dimensions: {hsv.shape}"
        )

    if mask.shape != (512, 512):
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

    return rgb, hsv, mask


# =====================================================
# SECTION 05: FEATURE EXTRACTION
# =====================================================

def extract_training_features(metadata, extractor):
    """
    Extract color features from all training paintings.

    Failed records are recorded separately.
    The extraction is considered successful only when
    every expected painting has been processed.
    """

    feature_records = []

    failure_records = []

    start_time = time.perf_counter()

    total = len(metadata)

    for index, row in metadata.iterrows():

        sample_id = row["sample_id"]

        filename = row["filename"]

        class_name = row["class_name"]

        sample_start = time.perf_counter()

        try:

            # Load verified preprocessed representations.
            rgb, hsv, mask = load_preprocessed_images(row)

            # Extract the 91-dimensional feature vector.
            features = extractor.extract(
                rgb,
                hsv,
                mask
            )

            if features.shape != (EXPECTED_FEATURES,):
                raise ValueError(
                    f"Unexpected feature dimensions: {features.shape}"
                )

            if not np.isfinite(features).all():
                raise ValueError(
                    "Non-finite feature values detected."
                )

            # Preserve sample identity and labels.
            record = {
                "sample_id": sample_id,
                "filename": filename,
                "class_name": class_name,
                "split": "train",
                "original_sha256": row.get(
                    "original_sha256",
                    ""
                ),
            }

            # Add named numerical descriptors.
            record.update(
                dict(
                    zip(
                        extractor.feature_names,
                        features.tolist()
                    )
                )
            )

            record["extraction_time_ms"] = (
                time.perf_counter() - sample_start
            ) * 1000

            feature_records.append(record)

            print(
                f"[{index + 1:03d}/{total:03d}] "
                f"{sample_id} | {class_name} | SUCCESS"
            )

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

    return (
        feature_records,
        failure_records,
        elapsed_seconds
    )


# =====================================================
# SECTION 06: SAVE FEATURE DATASET
# =====================================================

def save_feature_outputs(
    feature_records,
    failure_records,
    elapsed_seconds,
    extractor,
    metadata
):
    """Save feature matrix, schema, failures and summary."""

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    METRICS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    feature_path = (
        OUTPUT_DIRECTORY
        / "train_color_features.csv"
    )

    schema_path = (
        OUTPUT_DIRECTORY
        / "train_color_feature_schema.json"
    )

    summary_path = (
        METRICS_DIRECTORY
        / "color_feature_extraction_summary.json"
    )

    failure_path = (
        METRICS_DIRECTORY
        / "color_feature_extraction_failures.csv"
    )

    # Define the exact feature dataset columns.
    columns = [
        "sample_id",
        "filename",
        "class_name",
        "split",
        "original_sha256",
        *extractor.feature_names,
        "extraction_time_ms",
    ]

    feature_df = pd.DataFrame(
        feature_records,
        columns=columns
    )

    # Save the feature matrix only if all records succeeded.
    if not failure_records:

        feature_df.to_csv(
            feature_path,
            index=False,
            float_format="%.12g"
        )

    else:

        print(
            "WARNING: Feature matrix not published "
            "because extraction failures occurred."
        )

    # Save failures for diagnostic purposes.
    pd.DataFrame(
        failure_records,
        columns=[
            "sample_id",
            "filename",
            "class_name",
            "split",
            "error",
        ]
    ).to_csv(
        failure_path,
        index=False
    )

    # Save the feature schema.
    schema = {
        "experiment": "F01",
        "feature_family": "color",
        "feature_count": len(extractor.feature_names),
        "feature_names": extractor.feature_names,
        "histogram_normalization": "L1",
        "mask_policy": "Exclude pixels where mask equals zero",
        "training_samples_expected": EXPECTED_SAMPLES,
        "split": "train",
    }

    with schema_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            schema,
            file,
            indent=4
        )

    # Calculate class distribution.
    class_distribution = {
        str(key): int(value)
        for key, value in metadata["class_name"].value_counts().items()
    }

    # Calculate extraction statistics.
    successful = len(feature_records)

    failed = len(failure_records)

    summary = {
        "experiment": "F01",
        "feature_family": "color",
        "dataset": "CUC-2019",
        "split": "train",
        "expected_images": EXPECTED_SAMPLES,
        "successful_images": successful,
        "failed_images": failed,
        "success_percentage": (
            successful / EXPECTED_SAMPLES * 100
        ),
        "features_per_image": EXPECTED_FEATURES,
        "total_feature_values": (
            successful * EXPECTED_FEATURES
        ),
        "feature_matrix_shape": [
            successful,
            EXPECTED_FEATURES
        ],
        "feature_names_count": len(extractor.feature_names),
        "elapsed_seconds": elapsed_seconds,
        "mean_extraction_time_ms": (
            float(
                feature_df["extraction_time_ms"].mean()
            )
            if successful else None
        ),
        "feature_config_sha256": calculate_sha256(
            CONFIG_PATH
        ),
        "class_distribution": class_distribution,
        "feature_matrix": str(
            feature_path.relative_to(PROJECT_ROOT)
        ),
        "feature_schema": str(
            schema_path.relative_to(PROJECT_ROOT)
        ),
        "status": (
            "completed"
            if successful == EXPECTED_SAMPLES and failed == 0
            else "failed"
        ),
    }

    with summary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    return summary


# =====================================================
# SECTION 07: MAIN EXECUTION
# =====================================================

def main():
    """Execute the complete training color extraction."""

    print("=" * 65)
    print("PHASE 04: TRAINING COLOR FEATURE EXTRACTION")
    print("=" * 65)

    # Initialize feature extraction.
    extractor = ColorFeatureExtractor(
        CONFIG_PATH
    )

    if len(extractor.feature_names) != EXPECTED_FEATURES:
        raise ValueError(
            "Unexpected color feature configuration."
        )

    # Load frozen training metadata.
    metadata = load_training_metadata()

    print("\nTraining samples:", len(metadata))

    print("Features per sample:", len(extractor.feature_names))

    print("\n========== CLASS DISTRIBUTION ==========")

    print(metadata["class_name"].value_counts())

    # Extract features.
    records, failures, elapsed = extract_training_features(
        metadata,
        extractor
    )

    # Save extraction outputs.
    summary = save_feature_outputs(
        records,
        failures,
        elapsed,
        extractor,
        metadata
    )

    print("\n========== EXTRACTION SUMMARY ==========")

    print(json.dumps(summary, indent=4))

    if summary["status"] != "completed":

        print("\nCOLOR FEATURE EXTRACTION: FAILED")

        return 1

    print("\nCOLOR FEATURE EXTRACTION: PASSED")

    return 0


if __name__ == "__main__":

    sys.exit(main())
