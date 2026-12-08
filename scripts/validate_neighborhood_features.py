
"""
Chinese Painting Aesthetic Classification

Validate the 25-dimensional Neighborhood Difference
Descriptor across all 395 training paintings.

The independent test dataset is never accessed.
"""

from pathlib import Path
import json
import time
import sys

import cv2
import numpy as np
import pandas as pd


# =====================================================
# PROJECT ROOT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.extract_color_dataset import (
    load_training_metadata,
    load_preprocessed_images
)

from src.features.original_cuc_features import (
    OriginalCUCFeatureExtractor
)


# =====================================================
# SECTION 01: PROJECT PATHS
# =====================================================


OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
)

OUTPUT_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True
)

FEATURE_OUTPUT = (
    OUTPUT_DIRECTORY
    / "neighborhood_features_train.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIRECTORY
    / "neighborhood_validation_summary.json"
)

EXPECTED_SAMPLES = 395
EXPECTED_FEATURES = 25


# =====================================================
# SECTION 02: LOAD TRAINING METADATA
# =====================================================

metadata = load_training_metadata()

if len(metadata) != EXPECTED_SAMPLES:
    raise ValueError(
        f"Expected 395 samples, found {len(metadata)}."
    )

print("========== NDD DATASET VALIDATION ==========")
print("Training samples:", len(metadata))


# =====================================================
# SECTION 03: INITIALIZE EXTRACTOR
# =====================================================

extractor = OriginalCUCFeatureExtractor()

records = []

start_time = time.perf_counter()


# =====================================================
# SECTION 04: EXTRACT ALL TRAINING FEATURES
# =====================================================

for index, row in metadata.iterrows():

    # Load and verify preprocessed images.
    rgb, hsv, mask = load_preprocessed_images(row)

    # Convert RGB into grayscale.
    grayscale = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    # Extract 25 neighborhood descriptors.
    features = (
        extractor.extract_neighborhood_difference_features(
            grayscale=grayscale,
            mask=mask
        )
    )

    # Validate feature dimensions.
    if len(features) != EXPECTED_FEATURES:
        raise ValueError(
            f"Invalid feature count: {row['sample_id']}"
        )

    values = np.asarray(
        list(features.values()),
        dtype=np.float64
    )

    # Validate numerical values.
    if not np.isfinite(values).all():
        raise ValueError(
            f"Non-finite values: {row['sample_id']}"
        )

    if not np.all(
        (values >= 0) & (values <= 1)
    ):
        raise ValueError(
            f"Out-of-range values: {row['sample_id']}"
        )

    # Store sample metadata and features.
    record = {
        "sample_id": row["sample_id"],
        "filename": row["filename"],
        "class_name": row["class_name"],
        **features
    }

    records.append(record)

    if (index + 1) % 50 == 0:
        print(
            f"Processed {index + 1}/{EXPECTED_SAMPLES}"
        )


# =====================================================
# SECTION 05: BUILD FEATURE DATASET
# =====================================================

df = pd.DataFrame(records)

feature_columns = [
    f"N{i:02d}"
    for i in range(1, 26)
]

if len(df) != EXPECTED_SAMPLES:
    raise ValueError("Unexpected dataset size.")

if df["sample_id"].duplicated().any():
    raise ValueError("Duplicate sample IDs detected.")

if df[feature_columns].isna().any().any():
    raise ValueError("Missing feature values detected.")


# =====================================================
# SECTION 06: FEATURE STATISTICS
# =====================================================

feature_statistics = df[
    feature_columns
].describe().T

zero_variance = (
    df[feature_columns].std() == 0
)

constant_features = zero_variance[
    zero_variance
].index.tolist()

summary = {
    "experiment": "NDD Training Dataset Validation",
    "training_samples": len(df),
    "feature_dimensions": len(feature_columns),
    "independent_test_accessed": False,
    "all_values_finite": bool(
        np.isfinite(
            df[feature_columns].to_numpy()
        ).all()
    ),
    "all_values_within_range": bool(
        (
            (df[feature_columns] >= 0)
            & (df[feature_columns] <= 1)
        ).all().all()
    ),
    "missing_values": int(
        df[feature_columns].isna().sum().sum()
    ),
    "constant_features": constant_features,
    "constant_feature_count": len(constant_features),
    "feature_statistics": {
        column: {
            "mean": float(
                df[column].mean()
            ),
            "std": float(
                df[column].std()
            ),
            "minimum": float(
                df[column].min()
            ),
            "maximum": float(
                df[column].max()
            )
        }
        for column in feature_columns
    },
    "class_distribution": {
        str(key): int(value)
        for key, value in (
            df["class_name"].value_counts().items()
        )
    },
    "processing_time_seconds": (
        time.perf_counter() - start_time
    )
}


# =====================================================
# SECTION 07: SAVE RESULTS
# =====================================================

df.to_csv(
    FEATURE_OUTPUT,
    index=False
)

with SUMMARY_OUTPUT.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# =====================================================
# SECTION 08: DISPLAY RESULTS
# =====================================================

print("\n========== NDD FEATURE SUMMARY ==========")

print("Samples:", len(df))
print("Feature dimensions:", len(feature_columns))

print(
    "All finite:",
    summary["all_values_finite"]
)

print(
    "Within [0, 1]:",
    summary["all_values_within_range"]
)

print(
    "Missing values:",
    summary["missing_values"]
)

print(
    "Constant features:",
    constant_features
)

print("\n========== FEATURE STATISTICS ==========")

print(
    feature_statistics[
        ["mean", "std", "min", "max"]
    ].round(6).to_string()
)

print("\n========== CLASS DISTRIBUTION ==========")

print(
    df["class_name"].value_counts().to_string()
)

print("\n========== SAVED ARTIFACTS ==========")

print(FEATURE_OUTPUT)
print(SUMMARY_OUTPUT)

print("\nNDD DATASET VALIDATION COMPLETED.")
