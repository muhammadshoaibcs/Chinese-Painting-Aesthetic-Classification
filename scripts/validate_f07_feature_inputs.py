
"""
F07: Final Feature Fusion
Step 01: Validate and align feature extraction inputs.

This script:
1. Loads F01, F02, F04, and F06 feature datasets.
2. Validates sample IDs and metadata consistency.
3. Checks feature names and numerical values.
4. Checks missing and infinite values.
5. Verifies that feature columns do not overlap.
6. Reports the expected final fused dimensions.

No original feature files are modified.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# 1. Project configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "F01_COLOR": "outputs/features/color/train_color_features.csv",
    "F02_TEXTURE": "outputs/features/texture/train_texture_features.csv",
    "F04_COMPOSITION": "outputs/features/composition/train_composition_features.csv",
    "F06_STRUCTURAL": "outputs/features/structural_reduced/train_structural_reduced_features.csv",
}

METADATA_COLUMNS = [
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
]

EXCLUDED_COLUMNS = METADATA_COLUMNS + [
    "extraction_time_ms"
]


# ---------------------------------------------------------
# 2. Load feature datasets
# ---------------------------------------------------------

datasets = {}
feature_columns = {}

print("=" * 70)
print("F07: FEATURE INPUT VALIDATION")
print("=" * 70)

for name, relative_path in FILES.items():

    file_path = PROJECT_ROOT / relative_path

    if not file_path.is_file():
        raise FileNotFoundError(
            f"{name}: Missing input file: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        dtype={"sample_id": str}
    )

    # Check required metadata.
    missing_metadata = [
        col for col in METADATA_COLUMNS
        if col not in df.columns
    ]

    if missing_metadata:
        raise ValueError(
            f"{name}: Missing metadata columns: {missing_metadata}"
        )

    # Reject duplicate column names.
    if df.columns.duplicated().any():
        raise ValueError(
            f"{name}: Duplicate column names detected."
        )

    # Check sample IDs.
    if df["sample_id"].isna().any():
        raise ValueError(f"{name}: Missing sample IDs.")

    if df["sample_id"].duplicated().any():
        raise ValueError(f"{name}: Duplicate sample IDs.")

    # Identify feature columns.
    features = [
        col for col in df.columns
        if col not in EXCLUDED_COLUMNS
    ]

    if not features:
        raise ValueError(f"{name}: No feature columns found.")

    datasets[name] = df.set_index("sample_id", drop=False)
    feature_columns[name] = features

    print(f"\n{name}")
    print("-" * 50)
    print("Samples:", len(df))
    print("Features:", len(features))
    print("Loaded successfully.")


# ---------------------------------------------------------
# 3. Validate sample ID consistency
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("SAMPLE ID VALIDATION")
print("=" * 70)

reference_name = "F01_COLOR"
reference_ids = datasets[reference_name].index

for name, df in datasets.items():

    missing_ids = set(reference_ids) - set(df.index)
    extra_ids = set(df.index) - set(reference_ids)

    if missing_ids or extra_ids:
        raise ValueError(
            f"{name}: Sample ID mismatch. "
            f"Missing={len(missing_ids)}, Extra={len(extra_ids)}"
        )

    print(f"{name}: Sample IDs match.")

print("Total aligned samples:", len(reference_ids))


# ---------------------------------------------------------
# 4. Validate metadata consistency
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("METADATA CONSISTENCY VALIDATION")
print("=" * 70)

reference = datasets[reference_name].loc[
    reference_ids, METADATA_COLUMNS
]

for name, df in datasets.items():

    aligned = df.loc[reference_ids, METADATA_COLUMNS]

    for column in METADATA_COLUMNS[1:]:

        matches = reference[column].eq(
            aligned[column]
        )

        if not matches.all():
            mismatch_count = int((~matches).sum())

            raise ValueError(
                f"{name}: Metadata mismatch in '{column}'. "
                f"Mismatch count: {mismatch_count}"
            )

    print(f"{name}: Metadata matches reference.")


# ---------------------------------------------------------
# 5. Validate numerical feature values
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("NUMERICAL FEATURE VALIDATION")
print("=" * 70)

for name, df in datasets.items():

    features = feature_columns[name]
    feature_df = df[features]

    non_numeric = [
        col for col in features
        if not pd.api.types.is_numeric_dtype(feature_df[col])
    ]

    if non_numeric:
        raise ValueError(
            f"{name}: Non-numeric features: {non_numeric[:10]}"
        )

    values = feature_df.to_numpy(dtype=np.float64)

    missing_count = int(np.isnan(values).sum())
    infinite_count = int(np.isinf(values).sum())

    if missing_count or infinite_count:
        raise ValueError(
            f"{name}: Invalid values detected. "
            f"NaN={missing_count}, Inf={infinite_count}"
        )

    print(
        f"{name}: Valid numerical values. "
        f"NaN={missing_count}, Inf={infinite_count}"
    )


# ---------------------------------------------------------
# 6. Validate feature column uniqueness
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE COLUMN VALIDATION")
print("=" * 70)

all_features = []

for name, features in feature_columns.items():

    duplicates = set(all_features).intersection(features)

    if duplicates:
        raise ValueError(
            f"{name}: Overlapping feature names: {duplicates}"
        )

    all_features.extend(features)

    print(f"{name}: {len(features)} unique features.")


# ---------------------------------------------------------
# 7. Final validation summary
# ---------------------------------------------------------

total_features = len(all_features)
total_samples = len(reference_ids)

print("\n" + "=" * 70)
print("F07 INPUT VALIDATION SUMMARY")
print("=" * 70)

for name, features in feature_columns.items():
    print(f"{name}: {len(features)} features")

print("-" * 50)
print("Total samples:", total_samples)
print("Total fused features:", total_features)
print(
    "Expected fused matrix:",
    f"({total_samples}, {total_features})"
)

print("\nRESULT: ALL F07 INPUT VALIDATIONS PASSED.")
print("Ready for feature alignment and concatenation.")
