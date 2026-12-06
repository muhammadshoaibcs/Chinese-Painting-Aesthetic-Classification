
"""
Chinese Painting Aesthetic Classification

Phase 04: F04 Training Dataset Composition Feature Extraction

Purpose:
    Extract 160 spatial composition descriptors from all
    395 preprocessed training paintings.

Feature groups:
    1. Regional RGB statistics: 96
    2. Regional brightness statistics: 32
    3. Regional edge density: 16
    4. Regional valid-pixel ratio: 16

Input:
    datasets/processed/metadata/train_preprocessing_metadata.csv

Output:
    outputs/features/composition/train_composition_features.csv
    outputs/features/composition/train_composition_feature_schema.json
    outputs/metrics/composition_feature_extraction_summary.json
    outputs/metrics/composition_feature_extraction_failures.csv

Important:
    Only the training partition is accessed.
    Original preprocessing SHA256 hashes are verified.
    The held-out test partition is never accessed.
"""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
from PIL import Image

from src.features.composition_features import (
    CompositionFeatureExtractor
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
    / "composition"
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
EXPECTED_FEATURES = 160
EXPECTED_RESOLUTION = (512, 512)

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
    Load and validate frozen training metadata.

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
        "rgb_path",
        "grayscale_path",
        "mask_path",
        "rgb_sha256",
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
            "Non-training records found in training metadata."
        )

    if metadata["status"].ne("success").any():
        raise ValueError(
            "Unsuccessful preprocessing records detected."
        )

    # Reject missing identifiers and hashes.
    for column in [
        "sample_id",
        "filename",
        "class_name",
        "original_sha256",
        "rgb_sha256",
        "grayscale_sha256",
        "mask_sha256",
    ]:

        if metadata[column].isna().any():
            raise ValueError(
                f"Missing values detected in {column}."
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
    Load RGB, grayscale and binary mask images.

    Verify all three files using their recorded SHA256 hashes.
    """

    # Resolve all paths relative to the project root.
    rgb_path = resolve_project_path(
        row["rgb_path"]
    )

    grayscale_path = resolve_project_path(
        row["grayscale_path"]
    )

    mask_path = resolve_project_path(
        row["mask_path"]
    )

    required_paths = [
        rgb_path,
        grayscale_path,
        mask_path,
    ]

    # Verify file availability.
    for path in required_paths:

        if not path.is_file():
            raise FileNotFoundError(path)

    # Verify RGB image integrity.
    verify_file_hash(
        rgb_path,
        row["rgb_sha256"]
    )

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

    # Load RGB representation.
    with Image.open(rgb_path) as image:

        rgb = np.asarray(
            image.convert("RGB"),
            dtype=np.uint8
        )

    # Load grayscale representation.
    with Image.open(grayscale_path) as image:

        grayscale = np.asarray(
            image.convert("L"),
            dtype=np.uint8
        )

    # Load valid-pixel mask.
    with Image.open(mask_path) as image:

        mask = np.asarray(
            image.convert("L"),
            dtype=np.uint8
        )

    # Validate production dimensions.
    if rgb.shape != (
        EXPECTED_RESOLUTION[0],
        EXPECTED_RESOLUTION[1],
        3
    ):

        raise ValueError(
            f"Invalid RGB dimensions: {rgb.shape}"
        )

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

    return rgb, grayscale, mask


# =====================================================
# SECTION 05: TRAINING FEATURE EXTRACTION
# =====================================================

def extract_training_features(metadata, extractor):
    """
    Extract 160 composition descriptors per painting.

    Failed records are recorded separately.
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

            # Load and verify preprocessed representations.
            rgb, grayscale, mask = load_preprocessed_images(
                row
            )

            # Extract spatial composition descriptors.
            features = extractor.extract(
                rgb,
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
                    "Non-finite composition features detected."
                )

            # Preserve sample identity and original label.
            record = {
                "sample_id": sample_id,
                "filename": filename,
                "class_name": class_name,
                "split": "train",
                "original_sha256": row["original_sha256"],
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

            # Record individual extraction time.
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
# SECTION 06: FEATURE SCHEMA GENERATION
# =====================================================

def generate_feature_schema(extractor):
    """Generate a machine-readable F04 feature schema."""

    grid_regions = (
        extractor.grid_rows
        * extractor.grid_columns
    )

    schema = {
        "experiment": "F04",
        "dataset": "CUC-2019",
        "feature_family": "Composition",
        "expected_samples": EXPECTED_SAMPLES,
        "expected_features": EXPECTED_FEATURES,
        "metadata_columns": METADATA_COLUMNS,
        "total_columns": (
            len(METADATA_COLUMNS)
            + EXPECTED_FEATURES
        ),
        "spatial_grid": {
            "rows": extractor.grid_rows,
            "columns": extractor.grid_columns,
            "total_regions": grid_regions,
        },
        "feature_groups": {
            "regional_rgb_statistics": {
                "features_per_region": 6,
                "total_features": 96,
                "statistics": [
                    "mean",
                    "standard_deviation",
                ],
                "channels": [
                    "red",
                    "green",
                    "blue",
                ],
                "normalization": "[0, 1]",
            },
            "regional_brightness_statistics": {
                "features_per_region": 2,
                "total_features": 32,
                "statistics": [
                    "mean",
                    "standard_deviation",
                ],
                "normalization": "[0, 1]",
            },
            "regional_edge_density": {
                "features_per_region": 1,
                "total_features": 16,
                "method": "Canny",
                "lower_threshold": extractor.canny_lower_threshold,
                "upper_threshold": extractor.canny_upper_threshold,
            },
            "regional_valid_pixel_ratio": {
                "features_per_region": 1,
                "total_features": 16,
                "definition": (
                    "Valid painting pixels divided by "
                    "total pixels in the spatial region"
                ),
            },
        },
        "feature_names": extractor.feature_names,
        "data_type": "float64",
        "image_resolution": list(EXPECTED_RESOLUTION),
        "padding_policy": (
            "Exclude artificial padding from regional "
            "image statistics and edge measurements"
        ),
        "dataset_partition": "train",
    }

    return schema


# =====================================================
# SECTION 07: FEATURE OUTPUT VALIDATION
# =====================================================


def validate_feature_matrix(feature_df, extractor):
    """Validate numerical features and dataset metadata."""

    expected_columns = (
        METADATA_COLUMNS
        + extractor.feature_names
    )

    if list(feature_df.columns) != expected_columns:
        raise ValueError(
            "Unexpected feature matrix columns or ordering."
        )

    if feature_df.shape != (
        EXPECTED_SAMPLES,
        len(expected_columns)
    ):
        raise ValueError(
            f"Unexpected feature matrix shape: {feature_df.shape}"
        )

    if feature_df["sample_id"].nunique() != EXPECTED_SAMPLES:
        raise ValueError("Duplicate sample IDs detected.")

    if feature_df["split"].ne("train").any():
        raise ValueError("Non-training records detected.")

    if feature_df.isnull().sum().sum() != 0:
        raise ValueError("Missing values detected.")

    numerical_features = feature_df[
        extractor.feature_names
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(numerical_features).all():
        raise ValueError("Non-finite numerical features detected.")

    # Validate RGB and brightness normalization.
    for index, name in enumerate(extractor.feature_names):

        if "_rgb_" in name or "_brightness_" in name:

            values = numerical_features[:, index]

            if np.any(values < 0.0) or np.any(values > 1.0):
                raise ValueError(
                    f"Normalization failure: {name}"
                )

    # Validate regional edge density.
    edge_columns = [
        name for name in extractor.feature_names
        if name.endswith("_edge_density")
    ]

    edge_values = feature_df[edge_columns].to_numpy()

    if np.any(edge_values < 0.0) or np.any(edge_values > 1.0):
        raise ValueError("Edge density outside [0, 1].")

    # Validate regional valid-pixel ratios.
    ratio_columns = [
        name for name in extractor.feature_names
        if name.endswith("_valid_pixel_ratio")
    ]

    ratio_values = feature_df[ratio_columns].to_numpy()

    if np.any(ratio_values < 0.0) or np.any(ratio_values > 1.0):
        raise ValueError("Valid-pixel ratios outside [0, 1].")

    print("Feature matrix validation: PASSED")


# =====================================================
# SECTION 08: SAVE EXTRACTION OUTPUTS
# =====================================================

def save_feature_outputs(
    feature_records,
    failure_records,
    elapsed_seconds,
    metadata,
    extractor
):
    """Save feature matrix, schema and extraction reports."""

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
        / "train_composition_features.csv"
    )

    schema_path = (
        OUTPUT_DIRECTORY
        / "train_composition_feature_schema.json"
    )

    summary_path = (
        METRICS_DIRECTORY
        / "composition_feature_extraction_summary.json"
    )

    failure_path = (
        METRICS_DIRECTORY
        / "composition_feature_extraction_failures.csv"
    )

    # Save extraction failures.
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

    successful = len(feature_records)

    failed = len(failure_records)

    class_distribution = (
        metadata["class_name"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    # Calculate mean extraction time.
    mean_extraction_time = (
        float(
            np.mean([
                record["extraction_time_ms"]
                for record in feature_records
            ])
        )
        if feature_records else None
    )

    # Build extraction summary.
    summary = {
        "experiment": "F04",
        "feature_family": "Composition",
        "dataset": "CUC-2019",
        "split": "train",
        "expected_images": EXPECTED_SAMPLES,
        "successful_images": successful,
        "failed_images": failed,
        "success_percentage": (
            successful / EXPECTED_SAMPLES * 100
        ),
        "expected_features_per_image": EXPECTED_FEATURES,
        "regional_rgb_features": 96,
        "regional_brightness_features": 32,
        "regional_edge_density_features": 16,
        "regional_valid_pixel_ratio_features": 16,
        "total_feature_columns": (
            len(METADATA_COLUMNS)
            + EXPECTED_FEATURES
        ),
        "mean_extraction_time_ms": mean_extraction_time,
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

    # Save summary regardless of extraction outcome.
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

    # Remove any previous feature matrix if extraction fails.
    if failed != 0 or successful != EXPECTED_SAMPLES:

        if feature_path.exists():
            feature_path.unlink()

        raise RuntimeError(
            "Composition extraction incomplete. "
            "Review the failure CSV and summary JSON."
        )

    # Construct the complete feature matrix.
    feature_df = pd.DataFrame(
        feature_records
    )

    expected_columns = (
        METADATA_COLUMNS
        + extractor.feature_names
    )

    feature_df = feature_df[
        expected_columns
    ]

    # Validate the feature matrix.
    validate_feature_matrix(
        feature_df,
        extractor
    )

    # Save the feature matrix.
    feature_df.to_csv(
        feature_path,
        index=False,
        float_format="%.12g"
    )

    # Generate and save feature schema.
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

    # Calculate output integrity fingerprints.
    summary["feature_matrix_sha256"] = (
        calculate_sha256(feature_path)
    )

    summary["feature_schema_sha256"] = (
        calculate_sha256(schema_path)
    )

    # Save final summary.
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


# =====================================================
# SECTION 09: MAIN EXECUTION
# =====================================================

def main():
    """Execute the complete F04 training extraction pipeline."""

    print("=" * 65)
    print("COMPOSITION FEATURE EXTRACTION: F04")
    print("=" * 65)

    # Load frozen training metadata.
    metadata = load_training_metadata()

    print(
        f"Training paintings: {len(metadata)}"
    )

    # Initialize the production extractor.
    extractor = CompositionFeatureExtractor(
        CONFIG_PATH
    )

    print(
        f"Spatial grid: "
        f"{extractor.grid_rows} x {extractor.grid_columns}"
    )

    print(
        f"Total composition features: "
        f"{len(extractor.feature_names)}"
    )

    # Extract training features.
    (
        feature_records,
        failure_records,
        elapsed_seconds
    ) = extract_training_features(
        metadata,
        extractor
    )

    # Save and validate all outputs.
    summary = save_feature_outputs(
        feature_records,
        failure_records,
        elapsed_seconds,
        metadata,
        extractor
    )

    print("\n" + "=" * 65)
    print("F04 EXTRACTION SUMMARY")
    print("=" * 65)

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nF04 COMPOSITION FEATURE EXTRACTION: PASSED")


if __name__ == "__main__":
    main()
