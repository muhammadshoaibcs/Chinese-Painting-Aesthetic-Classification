
"""
NDD Feature Correlation and Class-Wise Analysis.

Input:
    outputs/metrics/neighborhood_features_train.csv

Output:
    outputs/metrics/ndd_correlation_matrix.csv
    outputs/metrics/ndd_high_correlation_pairs.csv
    outputs/metrics/ndd_class_statistics.csv
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =====================================================
# SECTION 01: PATHS
# =====================================================

INPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "neighborhood_features_train.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
)

FEATURE_COLUMNS = [
    f"N{i:02d}" for i in range(1, 26)
]


# =====================================================
# SECTION 02: LOAD DATA
# =====================================================

df = pd.read_csv(INPUT_PATH)

if len(df) != 395:
    raise ValueError("Expected 395 training records.")

if df["sample_id"].duplicated().any():
    raise ValueError("Duplicate sample IDs detected.")

X = df[FEATURE_COLUMNS]

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Non-finite values detected.")


# =====================================================
# SECTION 03: PEARSON CORRELATION
# =====================================================

correlation = X.corr(method="pearson")

correlation_path = (
    OUTPUT_DIR / "ndd_correlation_matrix.csv"
)

correlation.to_csv(correlation_path)

print("========== NDD CORRELATION ANALYSIS ==========")

print("Feature dimensions:", len(FEATURE_COLUMNS))

# Extract unique feature pairs.
high_pairs = []

for i in range(len(FEATURE_COLUMNS)):

    for j in range(i + 1, len(FEATURE_COLUMNS)):

        feature_a = FEATURE_COLUMNS[i]
        feature_b = FEATURE_COLUMNS[j]

        coefficient = correlation.loc[
            feature_a,
            feature_b
        ]

        if abs(coefficient) >= 0.95:

            high_pairs.append({
                "feature_a": feature_a,
                "feature_b": feature_b,
                "pearson_correlation": coefficient
            })

high_pairs_df = pd.DataFrame(
    high_pairs,
    columns=[
        "feature_a",
        "feature_b",
        "pearson_correlation"
    ]
)

high_pairs_path = (
    OUTPUT_DIR / "ndd_high_correlation_pairs.csv"
)

high_pairs_df.to_csv(
    high_pairs_path,
    index=False
)

print("\nHigh correlation pairs (|r| >= 0.95):")

if high_pairs_df.empty:
    print("No highly correlated pairs detected.")
else:
    print(
        high_pairs_df.to_string(index=False)
    )


# =====================================================
# SECTION 04: CLASS-WISE STATISTICS
# =====================================================

class_statistics = (
    df.groupby("class_name")[FEATURE_COLUMNS]
    .agg(["mean", "std"])
)

class_statistics.to_csv(
    OUTPUT_DIR / "ndd_class_statistics.csv"
)

print("\n========== CLASS-WISE FEATURE MEANS ==========")

print(
    df.groupby("class_name")[FEATURE_COLUMNS]
    .mean()
    .round(4)
    .to_string()
)


# =====================================================
# SECTION 05: FEATURE VARIATION
# =====================================================

print("\n========== FEATURE VARIATION ==========")

statistics = pd.DataFrame({
    "mean": X.mean(),
    "std": X.std(),
    "minimum": X.min(),
    "maximum": X.max()
})

print(statistics.round(6).to_string())


# =====================================================
# SECTION 06: FINAL SUMMARY
# =====================================================

print("\n========== ANALYSIS SUMMARY ==========")

print("Training samples:", len(df))
print("Feature dimensions:", len(FEATURE_COLUMNS))
print("High correlation pairs:", len(high_pairs_df))

print("\nSaved artifacts:")
print(correlation_path)
print(high_pairs_path)
print(OUTPUT_DIR / "ndd_class_statistics.csv")

print("\nNDD CORRELATION ANALYSIS COMPLETED.")
