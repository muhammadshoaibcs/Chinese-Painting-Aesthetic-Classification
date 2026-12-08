
"""
Chinese Painting Aesthetic Classification

Experiment: CUC-inspired integrated feature extraction.

Training samples: 395
Core descriptors: 95
Neighborhood descriptors: 25
Total descriptors: 120

The independent test dataset is not accessed.
"""

from pathlib import Path
import sys
import json
import time
import inspect

import numpy as np
import pandas as pd
from PIL import Image

# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.original_cuc_features import (
    OriginalCUCFeatureExtractor
)

from src.features.extract_color_dataset import (
    load_training_metadata,
    load_preprocessed_images,
    resolve_project_path,
    verify_file_hash,
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs/features/original_cuc"
)

METRICS_DIR = PROJECT_ROOT / "outputs/metrics"

NDD_PATH = (
    METRICS_DIR / "neighborhood_features_train.csv"
)

EXPECTED_SAMPLES = 395

METADATA_COLUMNS = [
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
]

NDD_COLUMNS = [
    f"N{i:02d}" for i in range(1, 26)
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. LOAD GRAYSCALE REPRESENTATION
# =====================================================

def load_grayscale(row):
    """Load and verify the preprocessed grayscale image."""

    path = resolve_project_path(
        row["grayscale_path"]
    )

    verify_file_hash(
        path,
        row["grayscale_sha256"]
    )

    with Image.open(path) as image:
        grayscale = np.asarray(
            image.convert("L"),
            dtype=np.uint8
        )

    if grayscale.shape != (512, 512):
        raise ValueError(
            "Invalid grayscale dimensions."
        )

    return grayscale


# =====================================================
# 3. FEATURE EXTRACTION HELPER
# =====================================================

def call_extractor(method, images):
    """
    Supply the required image representations to
    each feature extraction method.

    Preserve existing default algorithm parameters.
    """

    parameters = inspect.signature(method).parameters

    kwargs = {}

    for name, parameter in parameters.items():

        if name in images:
            kwargs[name] = images[name]

        elif parameter.default is inspect.Parameter.empty:
            raise ValueError(
                f"Unsupported required parameter: "
                f"{method.__name__}.{name}"
            )

    result = method(**kwargs)

    if not isinstance(result, dict):
        raise TypeError(
            f"{method.__name__} must return a dictionary."
        )

    return result


# =====================================================
# 4. EXTRACT THE 95 CORE FEATURES
# =====================================================

def extract_core_features(extractor, images):
    """Combine seven validated feature families."""

    families = [
        ("color", extractor.extract, 71),

        ("boundary",
         extractor.extract_boundary_features, 10),

        ("dark_channel",
         extractor.extract_dark_channel_features, 10),

        ("line_segment",
         extractor.extract_line_segment_feature, 1),

        ("saliency",
         extractor.extract_saliency_feature, 1),

        ("blur",
         extractor.extract_blur_feature, 1),

        ("contrast",
         extractor.extract_contrast_feature, 1),
    ]

    features = {}

    for family, method, expected_count in families:

        result = call_extractor(method, images)

        if len(result) != expected_count:
            raise ValueError(
                f"{family}: expected {expected_count}, "
                f"found {len(result)}."
            )

        overlap = set(features) & set(result)

        if overlap:
            raise ValueError(
                f"Duplicate feature names: {overlap}"
            )

        features.update(result)

    if len(features) != 95:
        raise ValueError(
            "Expected exactly 95 core features."
        )

    values = np.asarray(
        list(features.values()),
        dtype=np.float64
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite core features detected."
        )

    return features


# =====================================================
# 5. LOAD AND VALIDATE NDD FEATURES
# =====================================================

def load_ndd_features(metadata):
    """Validate the previously extracted NDD dataset."""

    ndd = pd.read_csv(
        NDD_PATH,
        dtype={"sample_id": str}
    )

    required = [
        "sample_id",
        "filename",
        "class_name",
    ] + NDD_COLUMNS

    if set(ndd.columns) != set(required):
        raise ValueError("Unexpected NDD schema.")

    if len(ndd) != EXPECTED_SAMPLES:
        raise ValueError("Incorrect NDD sample count.")

    if not ndd["sample_id"].is_unique:
        raise ValueError("Duplicate NDD sample IDs.")

    if set(ndd["sample_id"]) != set(metadata["sample_id"]):
        raise ValueError("NDD sample alignment failed.")

    # Align NDD records to the frozen training metadata.
    ndd = ndd.set_index("sample_id").loc[
        metadata["sample_id"].tolist()
    ].reset_index()

    for column in ["filename", "class_name"]:

        if not np.array_equal(
            ndd[column].to_numpy(),
            metadata[column].to_numpy()
        ):
            raise ValueError(
                f"NDD {column} alignment failed."
            )

    values = ndd[NDD_COLUMNS].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(values).all():
        raise ValueError("Non-finite NDD features.")

    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Invalid NDD feature range.")

    return ndd


# =====================================================
# 6. DATASET-WIDE FEATURE EXTRACTION
# =====================================================

def main():

    start_time = time.perf_counter()

    print("=" * 65)
    print("CUC-INSPIRED INTEGRATED FEATURE EXTRACTION")
    print("=" * 65)

    metadata = load_training_metadata()

    ndd = load_ndd_features(metadata)

    extractor = OriginalCUCFeatureExtractor()

    print("\nTraining samples:", len(metadata))
    print("NDD features:", len(NDD_COLUMNS))
    print("NDD alignment: PASSED")

    records = []
    feature_names = None

    print("\n========== EXTRACTING CORE FEATURES ==========")

    for index, row in metadata.iterrows():

        try:

            rgb, hsv, mask = load_preprocessed_images(row)

            grayscale = load_grayscale(row)

            images = {
                "rgb": rgb,
                "hsv": hsv,
                "grayscale": grayscale,
                "mask": mask,
            }

            features = extract_core_features(
                extractor,
                images
            )

            # Ensure identical feature order for every image.
            if feature_names is None:

                feature_names = list(features.keys())

                print("\nFirst painting:", row["sample_id"])
                print("Core feature count:", len(features))
                print("First painting validation: PASSED\n")

            elif list(features.keys()) != feature_names:

                raise ValueError(
                    "Inconsistent core feature schema."
                )

            record = {
                column: row[column]
                for column in METADATA_COLUMNS
            }

            record.update(features)

            records.append(record)

        except Exception as error:

            raise RuntimeError(
                f"Extraction failed for "
                f"{row['sample_id']}: {error}"
            ) from error

        processed = len(records)

        if processed % 25 == 0 or processed == len(metadata):

            print(
                f"Processed {processed}/{len(metadata)}",
                flush=True
            )

    # Construct the core feature matrix.
    core_df = pd.DataFrame(records)

    if core_df.shape != (395, 100):
        raise ValueError(
            f"Unexpected core shape: {core_df.shape}"
        )

    # Integrate NDD by verified sample ID.
    full_df = core_df.merge(
        ndd[["sample_id"] + NDD_COLUMNS],
        on="sample_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    all_features = feature_names + NDD_COLUMNS

    if full_df.shape != (395, 125):
        raise ValueError(
            f"Unexpected full shape: {full_df.shape}"
        )

    if not np.array_equal(
        full_df["sample_id"].to_numpy(),
        core_df["sample_id"].to_numpy()
    ):
        raise ValueError("Sample order changed.")

    if not np.isfinite(
        full_df[all_features].to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid integrated features.")

    # Identify constant numerical features.
    constant_features = [
        column for column in all_features
        if full_df[column].nunique() <= 1
    ]

    # =================================================
    # 7. SAVE OUTPUT ARTIFACTS
    # =================================================

    core_path = (
        OUTPUT_DIR / "train_original_cuc_95_features.csv"
    )

    full_path = (
        OUTPUT_DIR / "train_original_cuc_features.csv"
    )

    schema_path = (
        OUTPUT_DIR / "original_cuc_feature_schema.json"
    )

    summary_path = (
        METRICS_DIR / "original_cuc_extraction_summary.json"
    )

    core_df.to_csv(core_path, index=False)

    full_df.to_csv(full_path, index=False)

    schema = {
        "metadata_columns": METADATA_COLUMNS,
        "core_features": feature_names,
        "ndd_features": NDD_COLUMNS,
        "all_features": all_features,
        "core_dimensions": 95,
        "full_dimensions": 120,
    }

    with schema_path.open("w") as file:
        json.dump(schema, file, indent=2)

    elapsed = time.perf_counter() - start_time

    summary = {
        "training_samples": len(full_df),
        "core_dimensions": 95,
        "ndd_dimensions": 25,
        "total_dimensions": 120,
        "missing_values": int(
            full_df[all_features].isna().sum().sum()
        ),
        "constant_features": constant_features,
        "class_distribution": {
            str(key): int(value)
            for key, value in
            full_df["class_name"].value_counts().items()
        },
        "blur_threshold": 500.0,
        "independent_test_accessed": False,
        "execution_time_seconds": elapsed,
    }

    with summary_path.open("w") as file:
        json.dump(summary, file, indent=2)

    # =================================================
    # 8. FINAL VALIDATION REPORT
    # =================================================

    print("\n========== INTEGRATION SUMMARY ==========")

    print("Training samples:", len(full_df))
    print("Core features:", len(feature_names))
    print("NDD features:", len(NDD_COLUMNS))
    print("Total numerical features:", len(all_features))
    print("Core CSV shape:", core_df.shape)
    print("Full CSV shape:", full_df.shape)
    print("Missing values:", summary["missing_values"])
    print("Constant features:", constant_features)
    print("All numerical values finite: True")

    print("\n========== CLASS DISTRIBUTION ==========")

    print(full_df["class_name"].value_counts())

    print("\n========== SAVED ARTIFACTS ==========")

    for path in [
        core_path,
        full_path,
        schema_path,
        summary_path,
    ]:
        print(path)

    print(f"\nExecution time: {elapsed:.2f} seconds")

    print("\nFEATURE INTEGRATION COMPLETED.")


if __name__ == "__main__":
    main()
