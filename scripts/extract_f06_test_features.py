
"""
Chinese Painting Aesthetic Classification

F06: Independent Test Structural Feature Extraction

Purpose:
    Extract structural features from 99 independent test images
    and apply the verified training-fitted PCA transformer.

Important:
    - Reuses the original structural extraction methodology.
    - Never fits PCA on test data.
    - Preserves existing training artifacts.
    - Verifies image and model integrity.
"""

from pathlib import Path
import hashlib
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd


# =====================================================
# SECTION 01: PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.features import extract_structural_dataset as original


TEST_METADATA_PATH = (
    PROJECT_ROOT
    / "datasets/processed/metadata"
    / "test_preprocessing_metadata.csv"
)

TRAIN_REFERENCE_PATH = (
    PROJECT_ROOT
    / "outputs/features/structural_reduced"
    / "train_structural_reduced_features.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models/f06/f06_hog_pca.joblib"
)

RECOVERY_REPORT_PATH = (
    PROJECT_ROOT
    / "models/f06/f06_pca_recovery_report.json"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs/features/structural_reduced"
)

OUTPUT_PATH = (
    OUTPUT_DIRECTORY
    / "test_structural_reduced_features.csv"
)

SUMMARY_PATH = (
    PROJECT_ROOT
    / "outputs/metrics/f06_test_extraction_summary.json"
)

EXPECTED_SAMPLES = 99
EXPECTED_HOG_FEATURES = 34596
EXPECTED_RAW_FEATURES = 34610
EXPECTED_REDUCED_FEATURES = 114
PCA_COMPONENTS = 100

METADATA_COLUMNS = [
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
    "extraction_time_ms",
]


# =====================================================
# SECTION 02: FILE INTEGRITY
# =====================================================

def calculate_sha256(path):
    """Calculate SHA256 fingerprint of a file."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# =====================================================
# SECTION 03: LOAD TEST METADATA
# =====================================================

def load_test_metadata():
    """Load and validate the independent test metadata."""

    dataframe = pd.read_csv(
        TEST_METADATA_PATH,
        dtype={"sample_id": str}
    )

    if len(dataframe) != EXPECTED_SAMPLES:
        raise ValueError("Unexpected test sample count.")

    if dataframe["sample_id"].isna().any():
        raise ValueError("Missing sample IDs.")

    if dataframe["sample_id"].duplicated().any():
        raise ValueError("Duplicate test sample IDs.")

    if not dataframe["split"].eq("test").all():
        raise ValueError("Non-test samples detected.")

    if not dataframe["status"].eq("success").all():
        raise ValueError("Failed preprocessing records.")

    if not dataframe["target_width"].eq(512).all():
        raise ValueError("Unexpected image width.")

    if not dataframe["target_height"].eq(512).all():
        raise ValueError("Unexpected image height.")

    return dataframe


# =====================================================
# SECTION 04: LOAD VERIFIED PCA TRANSFORMER
# =====================================================

def load_verified_pca():
    """Load the recovered training-fitted PCA transformer."""

    with RECOVERY_REPORT_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    if report["status"] != "recovered_and_verified":
        raise ValueError("PCA recovery was not verified.")

    if report["partition_used_for_fit"] != "train":
        raise ValueError("Invalid PCA training partition.")

    if report["test_partition_accessed"]:
        raise ValueError("Unexpected test partition access.")

    actual_hash = calculate_sha256(MODEL_PATH)

    if actual_hash != report["pca_model_sha256"]:
        raise ValueError("PCA model SHA256 mismatch.")

    pca = joblib.load(MODEL_PATH)

    if pca.n_components_ != PCA_COMPONENTS:
        raise ValueError("Unexpected PCA components.")

    if pca.n_features_in_ != EXPECTED_HOG_FEATURES:
        raise ValueError("Unexpected PCA input dimensions.")

    hog_columns = report["hog_feature_order"]

    if len(hog_columns) != EXPECTED_HOG_FEATURES:
        raise ValueError("Invalid HOG feature schema.")

    print("PCA model integrity: PASSED")
    print("PCA training partition: train")
    print("PCA components:", pca.n_components_)

    return pca, hog_columns


# =====================================================
# SECTION 05: INITIALIZE ORIGINAL EXTRACTOR
# =====================================================

def initialize_extractor():
    """Reuse the original structural extractor class."""

    from src.features.structural_features import (
        StructuralFeatureExtractor
    )

    extractor = StructuralFeatureExtractor()

    feature_names = list(extractor.feature_names)

    if len(feature_names) != EXPECTED_RAW_FEATURES:
        raise ValueError(
            "Unexpected structural feature dimensions."
        )

    if len(set(feature_names)) != EXPECTED_RAW_FEATURES:
        raise ValueError("Duplicate feature names.")

    return extractor, feature_names


# =====================================================
# SECTION 06: EXTRACT TEST STRUCTURAL FEATURES
# =====================================================

def extract_test_features(
    metadata,
    extractor,
    feature_names,
    pca,
    hog_columns,
    reference,
):
    """Extract and reduce structural test features."""

    feature_index = {
        name: index
        for index, name in enumerate(feature_names)
    }

    # Preserve the exact HOG order used during PCA fitting.
    hog_indices = [
        feature_index[name]
        for name in hog_columns
    ]

    pca_columns = [
        f"pca_component_{index:03d}"
        for index in range(1, PCA_COMPONENTS + 1)
    ]

    # Reuse retained feature order from training output.
    retained_columns = [
        column
        for column in reference.columns
        if column not in METADATA_COLUMNS
        and column not in pca_columns
    ]

    if len(retained_columns) != 14:
        raise ValueError("Unexpected retained features.")

    retained_indices = [
        feature_index[name]
        for name in retained_columns
    ]

    records = []

    total = len(metadata)

    for index, row in metadata.reset_index(
        drop=True
    ).iterrows():

        sample_start = time.perf_counter()

        # Reuse original verified image-loading function.
        grayscale, mask = (
            original.load_preprocessed_images(row)
        )

        # Extract all original structural descriptors.
        raw_features = extractor.extract(
            grayscale,
            mask
        )

        if raw_features.shape != (
            EXPECTED_RAW_FEATURES,
        ):
            raise ValueError(
                "Unexpected raw feature dimensions."
            )

        if not np.isfinite(raw_features).all():
            raise ValueError("Invalid raw features.")

        # Match the original CSV numerical precision.
        raw_features = np.asarray(
            [
                float(f"{value:.12g}")
                for value in raw_features
            ],
            dtype=np.float64
        )

        # Select HOG descriptors in training order.
        hog_vector = raw_features[
            hog_indices
        ].reshape(1, -1)

        # IMPORTANT: Transform only. Never fit on test data.
        reduced_hog = pca.transform(
            hog_vector
        ).reshape(-1)

        retained_features = raw_features[
            retained_indices
        ]

        final_features = np.concatenate([
            reduced_hog,
            retained_features
        ])

        if final_features.shape != (
            EXPECTED_REDUCED_FEATURES,
        ):
            raise ValueError(
                "Unexpected reduced feature dimensions."
            )

        if not np.isfinite(final_features).all():
            raise ValueError("Invalid reduced features.")

        extraction_time_ms = (
            time.perf_counter() - sample_start
        ) * 1000

        record = {
            "sample_id": row["sample_id"],
            "filename": row["filename"],
            "class_name": row["class_name"],
            "split": "test",
            "original_sha256": row["original_sha256"],
            "extraction_time_ms": extraction_time_ms,
        }

        record.update(
            dict(
                zip(
                    pca_columns + retained_columns,
                    final_features
                )
            )
        )

        records.append(record)

        print(
            f"[{index + 1:03d}/{total:03d}] "
            f"{row['sample_id']} | "
            f"{row['class_name']} | SUCCESS"
        )

    return pd.DataFrame(records)


# =====================================================
# SECTION 07: FINAL VALIDATION
# =====================================================

def validate_output(result, reference):
    """Verify training and test feature compatibility."""

    if result.shape != (99, 120):
        raise ValueError(
            f"Unexpected output shape: {result.shape}"
        )

    if result.columns.tolist() != reference.columns.tolist():
        raise ValueError("Train/test feature schema mismatch.")

    if result["sample_id"].duplicated().any():
        raise ValueError("Duplicate output sample IDs.")

    if not result["split"].eq("test").all():
        raise ValueError("Invalid output partition.")

    overlap = set(result["sample_id"]).intersection(
        reference["sample_id"]
    )

    if overlap:
        raise ValueError("Train/test sample ID overlap.")

    hash_overlap = set(result["original_sha256"]).intersection(
        reference["original_sha256"]
    )

    if hash_overlap:
        raise ValueError("Train/test image hash overlap.")

    features = result.drop(
        columns=METADATA_COLUMNS
    )

    if not np.isfinite(
        features.to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("Invalid output numerical values.")

    print("\nTrain/test schema compatibility: PASSED")
    print("Train/test sample overlap:", len(overlap))
    print("Train/test hash overlap:", len(hash_overlap))


# =====================================================
# SECTION 08: MAIN EXECUTION
# =====================================================

def main():

    print("=" * 70)
    print("F06: INDEPENDENT TEST FEATURE EXTRACTION")
    print("=" * 70)

    start_time = time.perf_counter()

    metadata = load_test_metadata()

    reference = pd.read_csv(
        TRAIN_REFERENCE_PATH,
        dtype={"sample_id": str}
    )

    print("Test samples:", len(metadata))

    pca, hog_columns = load_verified_pca()

    extractor, feature_names = initialize_extractor()

    result = extract_test_features(
        metadata,
        extractor,
        feature_names,
        pca,
        hog_columns,
        reference,
    )

    validate_output(result, reference)

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        OUTPUT_PATH,
        index=False,
        float_format="%.12g"
    )

    # Reload saved CSV and repeat integrity validation.
    verified = pd.read_csv(
        OUTPUT_PATH,
        dtype={"sample_id": str}
    )

    validate_output(verified, reference)

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    summary = {
        "experiment": "F06",
        "partition": "test",
        "status": "completed",
        "samples": len(verified),
        "raw_structural_features": EXPECTED_RAW_FEATURES,
        "original_hog_features": EXPECTED_HOG_FEATURES,
        "pca_components": PCA_COMPONENTS,
        "retained_features": 14,
        "total_reduced_features": EXPECTED_REDUCED_FEATURES,
        "output_shape": list(verified.shape),
        "pca_fitted_on_test": False,
        "pca_model_sha256": calculate_sha256(MODEL_PATH),
        "output_sha256": calculate_sha256(OUTPUT_PATH),
        "execution_seconds": elapsed_seconds,
        "class_distribution": (
            verified["class_name"].value_counts().to_dict()
        ),
    }

    SUMMARY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 70)
    print("F06 TEST FEATURE EXTRACTION COMPLETED")
    print("=" * 70)

    print("Test samples:", len(verified))
    print("Original structural features:", EXPECTED_RAW_FEATURES)
    print("Reduced PCA components:", PCA_COMPONENTS)
    print("Retained structural features:", 14)
    print("Final feature dimensions:", EXPECTED_REDUCED_FEATURES)
    print("Final CSV shape:", verified.shape)
    print("PCA fitted on test data: False")
    print("Execution seconds:", round(elapsed_seconds, 2))
    print("Output:", OUTPUT_PATH)
    print("Summary:", SUMMARY_PATH)

    print("\nRESULT: F06 TEST EXTRACTION PASSED.")


if __name__ == "__main__":
    main()
