
"""
Chinese Painting Aesthetic Classification

Phase 04: Training Dataset Texture Feature Extraction (F02)

Purpose:
    Extract 70 mask-aware texture descriptors from all
    395 preprocessed training paintings.

Feature groups:
    1. GLCM: 60 descriptors
    2. LBP: 10 descriptors

Input:
    datasets/processed/metadata/train_preprocessing_metadata.csv

Output:
    outputs/features/texture/train_texture_features.csv
    outputs/features/texture/train_texture_feature_schema.json
    outputs/metrics/texture_feature_extraction_summary.json
    outputs/metrics/texture_feature_extraction_failures.csv

Important:
    Only training images are accessed.
    Original preprocessing hashes are verified.
    The held-out test dataset is never accessed.
"""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
from PIL import Image

from src.features.texture_features import TextureFeatureExtractor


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
    / "texture"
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
EXPECTED_FEATURES = 70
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
    Load and validate training preprocessing metadata.

    The held-out test metadata is never accessed.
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

    Verify both files using recorded SHA256 hashes.
    """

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
# SECTION 05: TEXTURE FEATURE EXTRACTION
# =====================================================

def extract_training_features(metadata, extractor):
    """
    Extract 70 texture descriptors from training paintings.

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

            # Load and verify preprocessed images.
            grayscale, mask = load_preprocessed_images(
                row
            )

            # Extract GLCM and LBP descriptors.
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

            # Preserve sample identity and labels.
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

            # Record processing time.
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
    """Generate a machine-readable feature schema."""

    feature_names = extractor.feature_names

    schema = {
        "experiment": "F02",
        "dataset": "CUC-2019",
        "feature_family": "Texture",
        "expected_samples": EXPECTED_SAMPLES,
        "expected_features": EXPECTED_FEATURES,
        "metadata_columns": METADATA_COLUMNS,
        "total_columns": (
            len(METADATA_COLUMNS)
            + EXPECTED_FEATURES
        ),
        "feature_groups": {
            "GLCM": {
                "feature_count": 60,
                "distances": extractor.distances,
                "angles_radians": extractor.angles,
                "properties": extractor.glcm_properties,
            },
            "LBP": {
                "feature_count": 10,
                "method": extractor.lbp_method,
                "radius": extractor.lbp_radius,
                "points": extractor.lbp_points,
                "bins": extractor.lbp_bins,
            },
        },
        "feature_names": feature_names,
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
        / "train_texture_features.csv"
    )

    schema_path = (
        OUTPUT_DIRECTORY
        / "train_texture_feature_schema.json"
    )

    summary_path = (
        METRICS_DIRECTORY
        / "texture_feature_extraction_summary.json"
    )

    failure_path = (
        METRICS_DIRECTORY
        / "texture_feature_extraction_failures.csv"
    )

    # Save failures even when extraction is unsuccessful.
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

    # Build deterministic class distribution.
    class_distribution = (
        metadata["class_name"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    # Generate extraction summary.
    summary = {
        "experiment": "F02",
        "feature_family": "Texture",
        "dataset": "CUC-2019",
        "split": "train",
        "expected_images": EXPECTED_SAMPLES,
        "successful_images": successful,
        "failed_images": failed,
        "success_percentage": (
            successful / EXPECTED_SAMPLES * 100
        ),
        "expected_features_per_image": EXPECTED_FEATURES,
        "glcm_features": 60,
        "lbp_features": 10,
        "total_feature_columns": (
            len(METADATA_COLUMNS)
            + EXPECTED_FEATURES
        ),
        "mean_extraction_time_ms": (
            float(
                np.mean([
                    record["extraction_time_ms"]
                    for record in feature_records
                ])
            )
            if feature_records else None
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

    # Do not publish a partial dataset as final.
    if failed != 0 or successful != EXPECTED_SAMPLES:

        if feature_path.exists():
            feature_path.unlink()

        raise RuntimeError(
            "Texture extraction incomplete. "
            "Review the failure CSV and summary JSON."
        )

    # Construct the complete feature matrix.
    feature_df = pd.DataFrame(feature_records)

    expected_columns = (
        METADATA_COLUMNS
        + extractor.feature_names
    )

    feature_df = feature_df[
        expected_columns
    ]

    # Validate final feature matrix.
    if feature_df.shape != (395, 76):

        raise ValueError(
            f"Unexpected feature matrix shape: "
            f"{feature_df.shape}"
        )

    if feature_df["sample_id"].nunique() != EXPECTED_SAMPLES:

        raise ValueError(
            "Duplicate sample IDs in feature matrix."
        )

    if feature_df.isnull().sum().sum() != 0:

        raise ValueError(
            "Missing values detected in feature matrix."
        )

    numerical_features = feature_df[
        extractor.feature_names
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(numerical_features).all():

        raise ValueError(
            "Non-finite numerical features detected."
        )

    # Verify LBP histogram normalization.
    lbp_columns = [
        name
        for name in extractor.feature_names
        if name.startswith("lbp_")
    ]

    lbp_sums = feature_df[
        lbp_columns
    ].sum(axis=1)

    if not np.allclose(
        lbp_sums.to_numpy(),
        1.0,
        atol=1e-6
    ):

        raise ValueError(
            "LBP histogram normalization failed."
        )

    # Save the complete feature matrix.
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

    # Add output integrity information to summary.
    summary["feature_matrix_sha256"] = (
        calculate_sha256(feature_path)
    )

    summary["feature_schema_sha256"] = (
        calculate_sha256(schema_path)
    )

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
# SECTION 08: MAIN EXECUTION
# =====================================================

def main():
    """Execute the complete F02 training extraction pipeline."""

    print("=" * 65)
    print("TEXTURE FEATURE EXTRACTION: F02")
    print("=" * 65)

    # Load training metadata.
    metadata = load_training_metadata()

    print(
        f"Training paintings: {len(metadata)}"
    )

    # Initialize the production extractor.
    extractor = TextureFeatureExtractor(
        CONFIG_PATH
    )

    print(
        f"GLCM features: 60"
    )

    print(
        f"LBP features: 10"
    )

    print(
        f"Total texture features: "
        f"{len(extractor.feature_names)}"
    )

    # Extract features from training paintings.
    (
        feature_records,
        failure_records,
        elapsed_seconds
    ) = extract_training_features(
        metadata,
        extractor
    )

    # Save and validate all extraction outputs.
    summary = save_feature_outputs(
        feature_records,
        failure_records,
        elapsed_seconds,
        metadata,
        extractor
    )

    print("\n" + "=" * 65)
    print("TEXTURE FEATURE EXTRACTION SUMMARY")
    print("=" * 65)

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nF02 TEXTURE FEATURE EXTRACTION: PASSED")


if __name__ == "__main__":

    main()
