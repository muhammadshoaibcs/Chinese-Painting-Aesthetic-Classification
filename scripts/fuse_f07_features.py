
"""
F07: Final Feature Fusion

Combines four feature configurations:
    F01 - Color (91 features)
    F02 - Texture (70 features)
    F04 - Composition (160 features)
    F06 - Structural PCA (114 features)

Expected output:
    395 samples x 435 features

Original feature extraction files remain unchanged.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# 1. Project configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILES = {
    "F01_COLOR": "outputs/features/color/train_color_features.csv",
    "F02_TEXTURE": "outputs/features/texture/train_texture_features.csv",
    "F04_COMPOSITION": "outputs/features/composition/train_composition_features.csv",
    "F06_STRUCTURAL": "outputs/features/structural_reduced/train_structural_reduced_features.csv",
}

OUTPUT_DIR = PROJECT_ROOT / "outputs/features/fused"

OUTPUT_CSV = OUTPUT_DIR / "train_fused_features.csv"
OUTPUT_JSON = OUTPUT_DIR / "f07_feature_inventory.json"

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
# 2. Load datasets
# ---------------------------------------------------------

print("=" * 70)
print("F07: FINAL FEATURE FUSION")
print("=" * 70)

datasets = {}
feature_columns = {}

for name, relative_path in INPUT_FILES.items():

    file_path = PROJECT_ROOT / relative_path

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    df = pd.read_csv(
        file_path,
        dtype={"sample_id": str}
    )

    if df["sample_id"].duplicated().any():
        raise ValueError(f"{name}: Duplicate sample IDs.")

    features = [
        col for col in df.columns
        if col not in EXCLUDED_COLUMNS
    ]

    datasets[name] = df.set_index(
        "sample_id",
        drop=False
    )

    feature_columns[name] = features

    print(
        f"{name}: {len(df)} samples, "
        f"{len(features)} features"
    )


# ---------------------------------------------------------
# 3. Establish reference sample order
# ---------------------------------------------------------

reference = datasets["F01_COLOR"]

reference_ids = reference.index

print("\nReference samples:", len(reference_ids))


# ---------------------------------------------------------
# 4. Align and validate feature blocks
# ---------------------------------------------------------

aligned_blocks = []

for name, df in datasets.items():

    if set(df.index) != set(reference_ids):
        raise ValueError(
            f"{name}: Sample IDs do not match."
        )

    # Align each dataset to the reference sample order.
    aligned = df.loc[reference_ids]

    # Extract only numerical feature columns.
    feature_block = aligned[feature_columns[name]]

    # Verify numerical integrity.
    values = feature_block.to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name}: NaN or infinite values detected."
        )

    aligned_blocks.append(feature_block)

    print(
        f"{name}: Alignment successful. "
        f"Shape={feature_block.shape}"
    )


# ---------------------------------------------------------
# 5. Concatenate all feature blocks
# ---------------------------------------------------------

fused_features = pd.concat(
    aligned_blocks,
    axis=1
)

# Preserve metadata only once.
metadata = reference.loc[
    reference_ids,
    METADATA_COLUMNS
]

# Combine metadata and fused numerical features.
final_df = pd.concat(
    [
        metadata.reset_index(drop=True),
        fused_features.reset_index(drop=True),
    ],
    axis=1
)


# ---------------------------------------------------------
# 6. Final integrity checks
# ---------------------------------------------------------

expected_features = sum(
    len(columns)
    for columns in feature_columns.values()
)

actual_features = len(fused_features.columns)

if actual_features != expected_features:
    raise ValueError(
        f"Feature count mismatch: "
        f"Expected {expected_features}, got {actual_features}"
    )

if fused_features.columns.duplicated().any():
    raise ValueError("Duplicate feature names detected.")

if not np.isfinite(
    fused_features.to_numpy(dtype=np.float64)
).all():
    raise ValueError("Invalid numerical values in fused matrix.")

if len(final_df) != len(reference_ids):
    raise ValueError("Unexpected sample count.")

if final_df["sample_id"].duplicated().any():
    raise ValueError("Duplicate sample IDs in final dataset.")

if final_df["class_name"].isna().any():
    raise ValueError("Missing class labels.")


# ---------------------------------------------------------
# 7. Save fused dataset
# ---------------------------------------------------------

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

final_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ---------------------------------------------------------
# 8. Generate feature inventory
# ---------------------------------------------------------

inventory = {
    "experiment": "F07_FINAL_FEATURE_FUSION",
    "description": "Early concatenation of four feature configurations",
    "samples": len(final_df),
    "feature_dimensions": actual_features,
    "expected_shape": [
        len(final_df),
        actual_features
    ],
    "feature_groups": {
        name: {
            "dimensions": len(columns),
            "columns": columns
        }
        for name, columns in feature_columns.items()
    },
    "input_files": INPUT_FILES,
    "output_file": str(OUTPUT_CSV.relative_to(PROJECT_ROOT)),
    "metadata_columns": METADATA_COLUMNS,
    "scaling_applied": False,
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
    json.dump(
        inventory,
        file,
        indent=4,
        ensure_ascii=False
    )


# ---------------------------------------------------------
# 9. Reload and verify saved output
# ---------------------------------------------------------

verified_df = pd.read_csv(
    OUTPUT_CSV,
    dtype={"sample_id": str}
)

if verified_df.shape != final_df.shape:
    raise ValueError("Saved dataset shape verification failed.")

if verified_df["sample_id"].tolist() != reference_ids.tolist():
    raise ValueError("Saved sample ordering verification failed.")


# ---------------------------------------------------------
# 10. Final report
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("F07 FEATURE FUSION COMPLETED")
print("=" * 70)

for name, columns in feature_columns.items():
    print(f"{name}: {len(columns)} features")

print("-" * 50)
print("Total samples:", len(final_df))
print("Total features:", actual_features)
print("Final CSV shape:", verified_df.shape)
print("Metadata columns:", len(METADATA_COLUMNS))
print("Feature columns:", actual_features)
print("NaN values:", int(fused_features.isna().sum().sum()))
print("Output CSV:", OUTPUT_CSV)
print("Feature inventory:", OUTPUT_JSON)

print("\nRESULT: F07 FUSION SUCCESSFUL.")
print("All saved output checks passed.")
