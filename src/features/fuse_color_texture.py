
"""
Chinese Painting Aesthetic Classification

Phase 04: F05 Color-Texture Feature Fusion

Purpose:
    Combine 91 color descriptors (F01) and 70 texture
    descriptors (F02) into a unified 161-dimensional
    feature representation.

Input:
    outputs/features/color/train_color_features.csv
    outputs/features/texture/train_texture_features.csv

Output:
    outputs/features/fusion/train_color_texture_features.csv
    outputs/features/fusion/train_color_texture_feature_schema.json
    outputs/metrics/f05_fusion_summary.json

Important:
    Only training feature matrices are accessed.
    Sample identities and original SHA256 references
    must match exactly.
    Original numerical feature values are preserved.
    Feature scaling is deferred to cross-validation.
"""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd


# =====================================================
# SECTION 01: PROJECT PATHS AND CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

COLOR_INPUT = (
    PROJECT_ROOT
    / "outputs/features/color/train_color_features.csv"
)

TEXTURE_INPUT = (
    PROJECT_ROOT
    / "outputs/features/texture/train_texture_features.csv"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs/features/fusion"
)

METRICS_DIRECTORY = (
    PROJECT_ROOT
    / "outputs/metrics"
)

CONFIG_PATH = (
    PROJECT_ROOT
    / "configs/feature_config.yaml"
)

EXPECTED_SAMPLES = 395
EXPECTED_COLOR_FEATURES = 91
EXPECTED_TEXTURE_FEATURES = 70
EXPECTED_TOTAL_FEATURES = 161

IDENTITY_COLUMNS = [
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
]

TIME_COLUMN = "extraction_time_ms"

EXPECTED_CLASSES = {
    "Majestic": 89,
    "Tranquil": 42,
    "Vibrant": 148,
    "Elegant": 82,
    "Desolate": 34,
}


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


# =====================================================
# SECTION 03: LOAD FEATURE MATRICES
# =====================================================

def load_feature_matrices():
    """
    Load the F01 color and F02 texture training matrices.

    The held-out test partition is never accessed.
    """

    for path in [COLOR_INPUT, TEXTURE_INPUT]:

        if not path.is_file():
            raise FileNotFoundError(path)

    color_df = pd.read_csv(
        COLOR_INPUT,
        dtype={"sample_id": str}
    )

    texture_df = pd.read_csv(
        TEXTURE_INPUT,
        dtype={"sample_id": str}
    )

    print("Color matrix:", color_df.shape)

    print("Texture matrix:", texture_df.shape)

    return color_df, texture_df


# =====================================================
# SECTION 04: INPUT VALIDATION
# =====================================================

def validate_feature_matrix(
    dataframe,
    matrix_name,
    expected_features
):
    """Validate sample identity and numerical integrity."""

    required_columns = (
        IDENTITY_COLUMNS + [TIME_COLUMN]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:

        raise ValueError(
            f"{matrix_name}: missing columns "
            f"{missing_columns}"
        )

    if len(dataframe) != EXPECTED_SAMPLES:

        raise ValueError(
            f"{matrix_name}: expected "
            f"{EXPECTED_SAMPLES} samples."
        )

    if dataframe["sample_id"].duplicated().any():

        raise ValueError(
            f"{matrix_name}: duplicate sample IDs."
        )

    if dataframe[IDENTITY_COLUMNS].isnull().any().any():

        raise ValueError(
            f"{matrix_name}: missing identity metadata."
        )

    if dataframe["split"].ne("train").any():

        raise ValueError(
            f"{matrix_name}: non-training samples detected."
        )

    # Identify numerical descriptors.
    excluded_columns = set(
        required_columns
    )

    feature_columns = [
        column
        for column in dataframe.columns
        if column not in excluded_columns
    ]

    if len(feature_columns) != expected_features:

        raise ValueError(
            f"{matrix_name}: expected {expected_features} "
            f"features; found {len(feature_columns)}."
        )

    # Ensure numerical data types.
    numerical = dataframe[
        feature_columns
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(numerical).all():

        raise ValueError(
            f"{matrix_name}: non-finite feature values."
        )

    # Validate extraction timing.
    timing = pd.to_numeric(
        dataframe[TIME_COLUMN],
        errors="coerce"
    )

    if timing.isna().any() or (timing < 0).any():

        raise ValueError(
            f"{matrix_name}: invalid extraction times."
        )

    return feature_columns


# =====================================================
# SECTION 05: SAMPLE ALIGNMENT
# =====================================================

def validate_alignment(color_df, texture_df):
    """
    Ensure both feature matrices describe identical paintings.
    """

    # Sort both matrices deterministically.
    color_df = color_df.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    texture_df = texture_df.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    # Compare every identity field.
    for column in IDENTITY_COLUMNS:

        if not color_df[column].equals(
            texture_df[column]
        ):

            raise ValueError(
                f"Sample alignment mismatch: {column}"
            )

    # Validate expected class distribution.
    distribution = (
        color_df["class_name"]
        .value_counts()
        .to_dict()
    )

    if distribution != EXPECTED_CLASSES:

        raise ValueError(
            f"Unexpected class distribution: {distribution}"
        )

    print("\nSample alignment: PASSED")

    print("Original image fingerprints: PASSED")

    print("Class distribution: PASSED")

    return color_df, texture_df


# =====================================================
# SECTION 06: FEATURE FUSION
# =====================================================

def fuse_features(
    color_df,
    texture_df,
    color_columns,
    texture_columns
):
    """
    Concatenate color and texture descriptors.

    Original feature values are preserved.
    Extraction times are combined as metadata.
    """

    # Preserve the five identity columns.
    fused_df = color_df[
        IDENTITY_COLUMNS
    ].copy()

    # Combine extraction times.
    fused_df[TIME_COLUMN] = (
        color_df[TIME_COLUMN].to_numpy(dtype=np.float64)
        +
        texture_df[TIME_COLUMN].to_numpy(dtype=np.float64)
    )

    # Append all 91 color descriptors.
    for column in color_columns:

        if column in fused_df.columns:
            raise ValueError(
                f"Duplicate feature name: {column}"
            )

        fused_df[column] = color_df[column].to_numpy()

    # Append all 70 texture descriptors.
    for column in texture_columns:

        if column in fused_df.columns:
            raise ValueError(
                f"Duplicate feature name: {column}"
            )

        fused_df[column] = texture_df[column].to_numpy()

    # Validate final dimensions.
    if fused_df.shape != (
        EXPECTED_SAMPLES,
        167
    ):

        raise ValueError(
            f"Unexpected fused matrix shape: "
            f"{fused_df.shape}"
        )

    # Validate unique samples.
    if not fused_df["sample_id"].is_unique:

        raise ValueError(
            "Duplicate sample IDs in fused matrix."
        )

    # Validate numerical descriptors.
    feature_columns = (
        color_columns + texture_columns
    )

    numerical = fused_df[
        feature_columns
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(numerical).all():

        raise ValueError(
            "Non-finite fused feature values detected."
        )

    return fused_df, feature_columns


# =====================================================
# SECTION 07: FEATURE SCHEMA
# =====================================================

def generate_feature_schema(
    color_columns,
    texture_columns
):
    """Generate a machine-readable fusion schema."""

    return {
        "experiment": "F05",
        "experiment_name": "Color-Texture Feature Fusion",
        "dataset": "CUC-2019",
        "split": "train",
        "expected_samples": EXPECTED_SAMPLES,
        "feature_families": {
            "color": {
                "source_experiment": "F01",
                "feature_count": len(color_columns),
                "feature_names": color_columns,
            },
            "texture": {
                "source_experiment": "F02",
                "feature_count": len(texture_columns),
                "feature_names": texture_columns,
            },
        },
        "total_numerical_features": EXPECTED_TOTAL_FEATURES,
        "metadata_columns": IDENTITY_COLUMNS + [TIME_COLUMN],
        "total_columns": 167,
        "feature_data_type": "float64",
        "fusion_method": "Horizontal concatenation",
        "feature_scaling": (
            "Deferred to training cross-validation pipeline"
        ),
        "test_partition_accessed": False,
        "class_distribution": EXPECTED_CLASSES,
    }


# =====================================================
# SECTION 08: SAVE OUTPUTS
# =====================================================

def save_outputs(
    fused_df,
    feature_columns,
    color_columns,
    texture_columns,
    elapsed_seconds
):
    """Save fused feature matrix, schema and summary."""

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
        / "train_color_texture_features.csv"
    )

    schema_path = (
        OUTPUT_DIRECTORY
        / "train_color_texture_feature_schema.json"
    )

    summary_path = (
        METRICS_DIRECTORY
        / "f05_fusion_summary.json"
    )

    # Save feature matrix.
    fused_df.to_csv(
        feature_path,
        index=False,
        float_format="%.12g"
    )

    # Generate feature schema.
    schema = generate_feature_schema(
        color_columns,
        texture_columns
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

    # Generate fusion summary.
    summary = {
        "experiment": "F05",
        "feature_family": "Color-Texture Fusion",
        "dataset": "CUC-2019",
        "split": "train",
        "expected_samples": EXPECTED_SAMPLES,
        "successful_samples": len(fused_df),
        "failed_samples": 0,
        "color_features": len(color_columns),
        "texture_features": len(texture_columns),
        "total_numerical_features": len(feature_columns),
        "metadata_columns": 6,
        "total_columns": fused_df.shape[1],
        "class_distribution": EXPECTED_CLASSES,
        "elapsed_seconds": elapsed_seconds,
        "color_input_sha256": calculate_sha256(
            COLOR_INPUT
        ),
        "texture_input_sha256": calculate_sha256(
            TEXTURE_INPUT
        ),
        "feature_config_sha256": calculate_sha256(
            CONFIG_PATH
        ),
        "feature_matrix_sha256": calculate_sha256(
            feature_path
        ),
        "feature_schema_sha256": calculate_sha256(
            schema_path
        ),
        "status": "completed",
    }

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
    """Execute the complete F05 fusion pipeline."""

    start_time = time.perf_counter()

    print("=" * 65)
    print("F05 COLOR-TEXTURE FEATURE FUSION")
    print("=" * 65)

    # Load F01 and F02 training matrices.
    color_df, texture_df = load_feature_matrices()

    # Validate individual feature matrices.
    color_columns = validate_feature_matrix(
        color_df,
        "F01 Color",
        EXPECTED_COLOR_FEATURES
    )

    texture_columns = validate_feature_matrix(
        texture_df,
        "F02 Texture",
        EXPECTED_TEXTURE_FEATURES
    )

    # Validate sample-level alignment.
    color_df, texture_df = validate_alignment(
        color_df,
        texture_df
    )

    # Fuse the two feature families.
    fused_df, feature_columns = fuse_features(
        color_df,
        texture_df,
        color_columns,
        texture_columns
    )

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    # Save all outputs.
    summary = save_outputs(
        fused_df,
        feature_columns,
        color_columns,
        texture_columns,
        elapsed_seconds
    )

    print("\n" + "=" * 65)
    print("F05 FUSION SUMMARY")
    print("=" * 65)

    print(json.dumps(
        summary,
        indent=4,
        ensure_ascii=False
    ))

    print("\nF05 COLOR-TEXTURE FEATURE FUSION: PASSED")


if __name__ == "__main__":
    main()
