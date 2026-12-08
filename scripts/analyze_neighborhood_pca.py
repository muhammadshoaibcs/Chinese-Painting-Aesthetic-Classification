
"""
NDD PCA Redundancy Analysis.

Input:
    outputs/metrics/neighborhood_features_train.csv

Purpose:
    Estimate dimensionality and explained variance
    of the 25 neighborhood descriptors.

Important:
    This is a training-only diagnostic.
    Final model PCA must be fitted inside each CV fold.
"""

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# =====================================================
# SECTION 01: PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================
# SECTION 02: LOAD TRAINING FEATURES
# =====================================================

df = pd.read_csv(INPUT_PATH)

feature_columns = [
    f"N{i:02d}" for i in range(1, 26)
]

X = df[feature_columns].to_numpy(
    dtype=np.float64
)

if X.shape != (395, 25):
    raise ValueError(
        f"Unexpected feature matrix shape: {X.shape}"
    )

if not np.isfinite(X).all():
    raise ValueError("Non-finite values detected.")


# =====================================================
# SECTION 03: STANDARDIZATION
# =====================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# =====================================================
# SECTION 04: PCA
# =====================================================

pca = PCA(
    n_components=None,
    svd_solver="full"
)

pca.fit(X_scaled)

explained = pca.explained_variance_ratio_

cumulative = np.cumsum(explained)

print("========== NDD PCA ANALYSIS ==========")

print("Original dimensions:", X.shape[1])
print("Training samples:", X.shape[0])

print("\n========== COMPONENT VARIANCE ==========")

for index, (individual, cumulative_value) in enumerate(
    zip(explained, cumulative),
    start=1
):

    print(
        f"PC{index:02d}: "
        f"Individual={individual:.6f} "
        f"Cumulative={cumulative_value:.6f}"
    )


# =====================================================
# SECTION 05: DIMENSIONALITY TARGETS
# =====================================================

targets = [0.90, 0.95, 0.99]

component_summary = {}

print("\n========== REQUIRED COMPONENTS ==========")

for target in targets:

    component_count = int(
        np.searchsorted(
            cumulative,
            target
        ) + 1
    )

    component_summary[
        f"{int(target * 100)}_percent"
    ] = component_count

    print(
        f"{target * 100:.0f}% variance: "
        f"{component_count} components"
    )


# =====================================================
# SECTION 06: SAVE RESULTS
# =====================================================

summary = {
    "experiment": "NDD PCA Redundancy Analysis",
    "training_samples": int(X.shape[0]),
    "original_dimensions": int(X.shape[1]),
    "standardization": "StandardScaler",
    "independent_test_accessed": False,
    "explained_variance_ratio": [
        float(value) for value in explained
    ],
    "cumulative_explained_variance": [
        float(value) for value in cumulative
    ],
    "required_components": component_summary
}

output_path = (
    OUTPUT_DIR
    / "ndd_pca_summary.json"
)

with output_path.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# =====================================================
# SECTION 07: FINAL OUTPUT
# =====================================================

print("\n========== PCA SUMMARY ==========")

print("Required components:", component_summary)

print("\nSaved:", output_path)

print("\nNDD PCA ANALYSIS COMPLETED.")

