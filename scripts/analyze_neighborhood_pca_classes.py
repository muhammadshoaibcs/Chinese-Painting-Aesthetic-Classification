
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

INPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "neighborhood_features_train.csv"
)

df = pd.read_csv(INPUT_PATH)

features = [f"N{i:02d}" for i in range(1, 26)]

X = df[features].to_numpy(dtype=float)
y = df["class_name"]

# Standardize training descriptors.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Fit diagnostic PCA on training data.
pca = PCA(n_components=3, svd_solver="full")
X_pca = pca.fit_transform(X_scaled)

# Create component dataset.
components = pd.DataFrame(
    X_pca,
    columns=["PC1", "PC2", "PC3"]
)

components["class_name"] = y.values

print("========== PCA CLASS ANALYSIS ==========")

print("\nExplained variance:")
for i, value in enumerate(
    pca.explained_variance_ratio_,
    start=1
):
    print(f"PC{i}: {value:.6f}")

print("\nClass-wise component means:")
print(
    components.groupby("class_name")[
        ["PC1", "PC2", "PC3"]
    ].mean().round(4)
)

print("\nClass-wise component standard deviations:")
print(
    components.groupby("class_name")[
        ["PC1", "PC2", "PC3"]
    ].std().round(4)
)

# Measure between-class and within-class variation.
print("\n========== DISCRIMINATIVE ANALYSIS ==========")

overall_mean = X_pca.mean(axis=0)

between_variance = np.zeros(3)
within_variance = np.zeros(3)

for class_name, group in components.groupby("class_name"):

    values = group[["PC1", "PC2", "PC3"]].to_numpy()

    class_mean = values.mean(axis=0)

    between_variance += (
        len(group) * (class_mean - overall_mean) ** 2
    )

    within_variance += (
        ((values - class_mean) ** 2).sum(axis=0)
    )

ratio = between_variance / np.maximum(
    within_variance, 1e-12
)

for i, value in enumerate(ratio, start=1):
    print(f"PC{i} between/within ratio: {value:.6f}")

print("\nPCA CLASS ANALYSIS COMPLETED")
