
"""
Chinese Painting Aesthetic Classification

F07: Independent Test Feature Fusion

Purpose:
    Combine F01, F02, F04 and F06 test features.

Training:
    395 samples, 435 numerical features.

Independent test:
    99 samples, 435 numerical features.

Important:
    - Training fusion is never modified.
    - Test labels are retained only as evaluation metadata.
    - No scaling or feature selection is performed.
    - Feature ordering must match the training fusion.
"""

from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd


# =====================================================
# SECTION 01: PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILES = {
    "F01_COLOR":
        "outputs/features/color/test_color_features.csv",

    "F02_TEXTURE":
        "outputs/features/texture/test_texture_features.csv",

    "F04_COMPOSITION":
        "outputs/features/composition/test_composition_features.csv",

    "F06_STRUCTURAL":
        "outputs/features/structural_reduced/test_structural_reduced_features.csv",
}

TRAIN_FUSION_PATH = (
    PROJECT_ROOT
    / "outputs/features/fused/train_fused_features.csv"
)

TRAIN_INVENTORY_PATH = (
    PROJECT_ROOT
    / "outputs/features/fused/f07_feature_inventory.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/features/fused"
)

OUTPUT_CSV = (
    OUTPUT_DIR / "test_fused_features.csv"
)

OUTPUT_JSON = (
    PROJECT_ROOT
    / "outputs/metrics/f07_test_fusion_summary.json"
)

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

EXPECTED_SAMPLES = 99
EXPECTED_FEATURES = 435


# =====================================================
# SECTION 02: FILE HASH UTILITY
# =====================================================

def calculate_sha256(file_path):
    """Calculate the SHA256 hash of a saved file."""

    digest = hashlib.sha256()

    with Path(file_path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# =====================================================
# SECTION 03: LOAD TRAINING REFERENCE
# =====================================================

print("=" * 70)
print("F07: INDEPENDENT TEST FEATURE FUSION")
print("=" * 70)

if not TRAIN_FUSION_PATH.is_file():
    raise FileNotFoundError(TRAIN_FUSION_PATH)

if not TRAIN_INVENTORY_PATH.is_file():
    raise FileNotFoundError(TRAIN_INVENTORY_PATH)

train_reference = pd.read_csv(
    TRAIN_FUSION_PATH,
    dtype={"sample_id": str}
)

with TRAIN_INVENTORY_PATH.open(
    "r",
    encoding="utf-8"
) as file:

    inventory = json.load(file)

if len(train_reference) != 395:
    raise ValueError(
        "Unexpected training sample count."
    )

if train_reference.shape != (395, 440):
    raise ValueError(
        f"Unexpected training fusion shape: "
        f"{train_reference.shape}"
    )

if inventory["feature_dimensions"] != EXPECTED_FEATURES:
    raise ValueError(
        "Training feature inventory mismatch."
    )

print("\nTraining reference:", train_reference.shape)


# =====================================================
# SECTION 04: LOAD AND VALIDATE TEST FEATURE FAMILIES
# =====================================================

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

    if len(df) != EXPECTED_SAMPLES:
        raise ValueError(
            f"{name}: Expected 99 samples, found {len(df)}."
        )

    if df["sample_id"].duplicated().any():
        raise ValueError(
            f"{name}: Duplicate sample IDs."
        )

    if not df["split"].eq("test").all():
        raise ValueError(
            f"{name}: Non-test samples detected."
        )

    features = [
        column
        for column in df.columns
        if column not in EXCLUDED_COLUMNS
    ]

    # Validate against the original training inventory.
    expected_columns = inventory[
        "feature_groups"
    ][name]["columns"]

    if features != expected_columns:
        raise ValueError(
            f"{name}: Feature schema differs from training."
        )

    if not set(METADATA_COLUMNS).issubset(df.columns):
        raise ValueError(
            f"{name}: Missing metadata columns."
        )

    datasets[name] = df.set_index(
        "sample_id",
        drop=False
    )

    feature_columns[name] = features

    print(
        f"{name}: {len(df)} samples, "
        f"{len(features)} features | PASSED"
    )


# =====================================================
# SECTION 05: ESTABLISH TEST SAMPLE ORDER
# =====================================================

reference = datasets["F01_COLOR"]

reference_ids = reference.index

if len(reference_ids) != EXPECTED_SAMPLES:
    raise ValueError("Unexpected reference sample count.")

print("\nReference test samples:", len(reference_ids))


# =====================================================
# SECTION 06: SAMPLE ALIGNMENT AND METADATA VALIDATION
# =====================================================

aligned_blocks = []

for name, df in datasets.items():

    if set(df.index) != set(reference_ids):
        raise ValueError(
            f"{name}: Test sample IDs do not match."
        )

    aligned = df.loc[reference_ids]

    # Verify all metadata against the reference.
    for column in METADATA_COLUMNS:

        if not aligned[column].equals(
            reference[column]
        ):
            raise ValueError(
                f"{name}: Metadata mismatch in {column}."
            )

    feature_block = aligned[
        feature_columns[name]
    ]

    values = feature_block.to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name}: NaN or infinite values detected."
        )

    aligned_blocks.append(feature_block)

    print(
        f"{name}: Alignment successful. "
        f"Shape={feature_block.shape}"
    )


# =====================================================
# SECTION 07: PREVENT TRAIN/TEST DATA LEAKAGE
# =====================================================

train_ids = set(
    train_reference["sample_id"]
)

test_ids = set(
    reference_ids
)

if not train_ids.isdisjoint(test_ids):
    raise ValueError(
        "Training and test sample overlap detected."
    )

train_hashes = set(
    train_reference["original_sha256"]
)

test_hashes = set(
    reference["original_sha256"]
)

if not train_hashes.isdisjoint(test_hashes):
    raise ValueError(
        "Training and test image hash overlap detected."
    )

print("\nTraining/test sample overlap: 0")
print("Training/test image hash overlap: 0")


# =====================================================
# SECTION 08: FEATURE CONCATENATION
# =====================================================

fused_features = pd.concat(
    aligned_blocks,
    axis=1
)

metadata = reference.loc[
    reference_ids,
    METADATA_COLUMNS
]

final_df = pd.concat(
    [
        metadata.reset_index(drop=True),
        fused_features.reset_index(drop=True),
    ],
    axis=1
)


# =====================================================
# SECTION 09: FINAL FUSION VALIDATION
# =====================================================

expected_feature_order = (
    train_reference.columns[
        len(METADATA_COLUMNS):
    ].tolist()
)

if fused_features.columns.tolist() != expected_feature_order:
    raise ValueError(
        "Fused feature ordering differs from training."
    )

if len(fused_features.columns) != EXPECTED_FEATURES:
    raise ValueError(
        "Expected exactly 435 fused features."
    )

if fused_features.columns.duplicated().any():
    raise ValueError(
        "Duplicate fused feature names."
    )

if final_df.shape != (99, 440):
    raise ValueError(
        f"Unexpected final shape: {final_df.shape}"
    )

if not np.isfinite(
    fused_features.to_numpy(dtype=np.float64)
).all():
    raise ValueError(
        "Invalid numerical values detected."
    )

if final_df["sample_id"].duplicated().any():
    raise ValueError(
        "Duplicate sample IDs in final matrix."
    )

if not final_df["split"].eq("test").all():
    raise ValueError(
        "Incorrect partition assignment."
    )

print("\nFinal shape:", final_df.shape)
print("Numerical features:", len(fused_features.columns))
print("Metadata columns:", len(METADATA_COLUMNS))
print("Feature ordering: MATCH")
print("Numerical integrity: PASSED")


# =====================================================
# SECTION 10: SAVE TEST FUSION
# =====================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_JSON.parent.mkdir(
    parents=True,
    exist_ok=True
)

final_df.to_csv(
    OUTPUT_CSV,
    index=False
)

# Reload saved CSV.
verified_df = pd.read_csv(
    OUTPUT_CSV,
    dtype={"sample_id": str}
)

if verified_df.shape != final_df.shape:
    raise ValueError(
        "Saved output shape verification failed."
    )

if verified_df.columns.tolist() != final_df.columns.tolist():
    raise ValueError(
        "Saved feature schema verification failed."
    )

if verified_df["sample_id"].tolist() != reference_ids.tolist():
    raise ValueError(
        "Saved sample ordering verification failed."
    )


# =====================================================
# SECTION 11: GENERATE EXECUTION SUMMARY
# =====================================================

summary = {
    "experiment": "F07_INDEPENDENT_TEST_FEATURE_FUSION",
    "status": "completed",
    "dataset": "CUC-2019",
    "partition": "test",
    "samples": len(final_df),
    "feature_dimensions": len(fused_features.columns),
    "metadata_columns": len(METADATA_COLUMNS),
    "output_shape": list(final_df.shape),
    "feature_groups": {
        name: len(columns)
        for name, columns in feature_columns.items()
    },
    "feature_order_matches_training": True,
    "training_test_sample_overlap": 0,
    "training_test_image_hash_overlap": 0,
    "nan_values": int(
        fused_features.isna().sum().sum()
    ),
    "infinite_values": 0,
    "scaling_applied": False,
    "output_file": str(
        OUTPUT_CSV.relative_to(PROJECT_ROOT)
    ),
    "output_sha256": calculate_sha256(OUTPUT_CSV),
    "training_inventory_sha256": calculate_sha256(
        TRAIN_INVENTORY_PATH
    ),
    "test_labels_used_for_model_training": False,
}

with OUTPUT_JSON.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4,
        ensure_ascii=False
    )


# =====================================================
# SECTION 12: FINAL REPORT
# =====================================================

print("\n" + "=" * 70)
print("F07 INDEPENDENT TEST FEATURE FUSION COMPLETED")
print("=" * 70)

for name, columns in feature_columns.items():

    print(
        f"{name}: {len(columns)} features"
    )

print("-" * 70)
print("Total samples:", len(final_df))
print("Total features:", len(fused_features.columns))
print("Final CSV shape:", final_df.shape)
print("NaN values:", summary["nan_values"])
print("Infinite values:", summary["infinite_values"])

print("\nOutput CSV:", OUTPUT_CSV)
print("Execution summary:", OUTPUT_JSON)

print("\nRESULT: F07 TEST FUSION SUCCESSFUL.")
