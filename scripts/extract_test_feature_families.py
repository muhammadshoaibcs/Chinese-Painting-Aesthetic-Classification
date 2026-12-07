
"""
Chinese Painting Aesthetic Classification

F01, F02 and F04: Independent Test Feature Extraction

Purpose:
    Extract color, texture and composition features from
    the frozen independent test partition.

Methodology:
    Reuse the original training feature extractors and
    original SHA256-verifying image loaders.

Important:
    - No training files are modified.
    - No test data is used to fit statistical transformations.
    - Feature names and ordering must match training exactly.
    - Partial feature matrices are never accepted as final outputs.
"""


from pathlib import Path
import json
import time
import sys

import numpy as np
import pandas as pd


# =====================================================
# SECTION 00: PROJECT ROOT AND PYTHON IMPORT PATH
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add the project root before importing local modules.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =====================================================
# SECTION 01: ORIGINAL FEATURE EXTRACTORS
# =====================================================

from src.features.color_features import ColorFeatureExtractor
from src.features.texture_features import TextureFeatureExtractor
from src.features.composition_features import CompositionFeatureExtractor

from src.features import extract_color_dataset as color_data
from src.features import extract_texture_dataset as texture_data
from src.features import extract_composition_dataset as composition_data


# =====================================================
# SECTION 02: PROJECT CONFIGURATION
# =====================================================

CONFIG_PATH = PROJECT_ROOT / "configs/feature_config.yaml"

TEST_METADATA_PATH = (
    PROJECT_ROOT
    / "datasets/processed/metadata/"
    / "test_preprocessing_metadata.csv"
)

from src.features import extract_color_dataset as color_data
from src.features import extract_texture_dataset as texture_data
from src.features import extract_composition_dataset as composition_data


# =====================================================
# SECTION 01: PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = PROJECT_ROOT / "configs/feature_config.yaml"

TEST_METADATA_PATH = (
    PROJECT_ROOT
    / "datasets/processed/metadata/"
    / "test_preprocessing_metadata.csv"
)

TRAIN_REFERENCE_PATHS = {
    "F01_COLOR": (
        PROJECT_ROOT
        / "outputs/features/color/train_color_features.csv"
    ),
    "F02_TEXTURE": (
        PROJECT_ROOT
        / "outputs/features/texture/train_texture_features.csv"
    ),
    "F04_COMPOSITION": (
        PROJECT_ROOT
        / "outputs/features/composition/train_composition_features.csv"
    ),
}

OUTPUT_PATHS = {
    "F01_COLOR": (
        PROJECT_ROOT
        / "outputs/features/color/test_color_features.csv"
    ),
    "F02_TEXTURE": (
        PROJECT_ROOT
        / "outputs/features/texture/test_texture_features.csv"
    ),
    "F04_COMPOSITION": (
        PROJECT_ROOT
        / "outputs/features/composition/test_composition_features.csv"
    ),
}

SUMMARY_PATH = (
    PROJECT_ROOT
    / "outputs/metrics/test_feature_extraction_summary.json"
)

EXPECTED_SAMPLES = 99

EXPECTED_FEATURE_COUNTS = {
    "F01_COLOR": 91,
    "F02_TEXTURE": 70,
    "F04_COMPOSITION": 160,
}

METADATA_COLUMNS = [
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
    "extraction_time_ms",
]


# =====================================================
# SECTION 02: INITIALIZE ORIGINAL EXTRACTORS
# =====================================================

def initialize_extractors():
    """Initialize the original feature extractors."""

    extractors = {
        "F01_COLOR": ColorFeatureExtractor(
            config_path=str(CONFIG_PATH)
        ),
        "F02_TEXTURE": TextureFeatureExtractor(
            config_path=str(CONFIG_PATH)
        ),
        "F04_COMPOSITION": CompositionFeatureExtractor(
            config_path=str(CONFIG_PATH)
        ),
    }

    print("\n========== EXTRACTOR INITIALIZATION ==========")

    for name, extractor in extractors.items():

        feature_count = len(extractor.feature_names)

        expected = EXPECTED_FEATURE_COUNTS[name]

        if feature_count != expected:
            raise ValueError(
                f"{name}: Expected {expected} features, "
                f"found {feature_count}."
            )

        print(f"{name}: {feature_count} features | PASSED")

    return extractors


# =====================================================
# SECTION 03: LOAD TEST METADATA
# =====================================================

def load_test_metadata():
    """Load and validate the independent test manifest."""

    if not TEST_METADATA_PATH.is_file():
        raise FileNotFoundError(TEST_METADATA_PATH)

    metadata = pd.read_csv(
        TEST_METADATA_PATH,
        dtype={"sample_id": str}
    )

    required_columns = [
        "sample_id",
        "filename",
        "class_name",
        "split",
        "original_sha256",
        "rgb_path",
        "hsv_path",
        "grayscale_path",
        "mask_path",
        "rgb_sha256",
        "hsv_sha256",
        "grayscale_sha256",
        "mask_sha256",
        "status",
    ]

    missing = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if missing:
        raise ValueError(
            f"Missing metadata columns: {missing}"
        )

    if len(metadata) != EXPECTED_SAMPLES:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLES} samples; "
            f"found {len(metadata)}."
        )

    if metadata["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs detected.")

    if not metadata["split"].eq("test").all():
        raise ValueError("Non-test samples detected.")

    if not metadata["status"].eq("success").all():
        raise ValueError("Failed preprocessing records detected.")

    if metadata["original_sha256"].duplicated().any():
        raise ValueError("Duplicate original image hashes detected.")

    # Preserve deterministic ordering.
    metadata = metadata.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    print("\n========== TEST METADATA ==========")
    print("Samples:", len(metadata))
    print("Partition:", metadata["split"].unique().tolist())
    print("Class distribution:")
    print(metadata["class_name"].value_counts().to_dict())

    return metadata


# =====================================================
# SECTION 04: LOAD AND VALIDATE TRAINING SCHEMAS
# =====================================================

def load_training_references():
    """Load training CSV schemas without accessing test data."""

    references = {}

    print("\n========== TRAINING SCHEMA VALIDATION ==========")

    for name, path in TRAIN_REFERENCE_PATHS.items():

        if not path.is_file():
            raise FileNotFoundError(path)

        reference = pd.read_csv(
            path,
            nrows=0
        )

        feature_columns = [
            column
            for column in reference.columns
            if column not in METADATA_COLUMNS
        ]

        expected = EXPECTED_FEATURE_COUNTS[name]

        if len(feature_columns) != expected:
            raise ValueError(
                f"{name}: Unexpected training feature count."
            )

        if len(set(feature_columns)) != len(feature_columns):
            raise ValueError(
                f"{name}: Duplicate training feature names."
            )

        references[name] = {
            "columns": reference.columns.tolist(),
            "feature_columns": feature_columns,
        }

        print(
            f"{name}: {len(feature_columns)} features | PASSED"
        )

    return references


# =====================================================
# SECTION 05: EXTRACT ONE TEST SAMPLE
# =====================================================

def extract_sample_features(row, extractors):
    """Extract all three feature families for one sample."""

    # ---------------------------------------------
    # F01: COLOR
    # ---------------------------------------------

    rgb, hsv, color_mask = (
        color_data.load_preprocessed_images(row)
    )

    color_features = extractors["F01_COLOR"].extract(
        rgb,
        hsv,
        color_mask
    )

    # ---------------------------------------------
    # F02: TEXTURE
    # ---------------------------------------------

    grayscale, texture_mask = (
        texture_data.load_preprocessed_images(row)
    )

    texture_features = extractors["F02_TEXTURE"].extract(
        grayscale,
        texture_mask
    )

    # ---------------------------------------------
    # F04: COMPOSITION
    # ---------------------------------------------

    comp_rgb, comp_grayscale, comp_mask = (
        composition_data.load_preprocessed_images(row)
    )

    composition_features = (
        extractors["F04_COMPOSITION"].extract(
            comp_rgb,
            comp_grayscale,
            comp_mask
        )
    )

    return {
        "F01_COLOR": color_features,
        "F02_TEXTURE": texture_features,
        "F04_COMPOSITION": composition_features,
    }


# =====================================================
# SECTION 06: BUILD FEATURE RECORDS
# =====================================================

def build_feature_records(
    metadata,
    extractors,
    references,
):
    """Extract test features and construct three datasets."""

    records = {
        "F01_COLOR": [],
        "F02_TEXTURE": [],
        "F04_COMPOSITION": [],
    }

    total = len(metadata)

    start_time = time.perf_counter()

    print("\n========== TEST FEATURE EXTRACTION ==========")

    for index, row in metadata.iterrows():

        sample_start = time.perf_counter()

        sample_id = row["sample_id"]

        try:

            features = extract_sample_features(
                row,
                extractors
            )

            for name, vector in features.items():

                expected = EXPECTED_FEATURE_COUNTS[name]

                if vector.shape != (expected,):
                    raise ValueError(
                        f"{name}: Invalid feature shape "
                        f"{vector.shape}"
                    )

                if not np.isfinite(vector).all():
                    raise ValueError(
                        f"{name}: Non-finite feature values."
                    )

            extraction_time_ms = (
                time.perf_counter() - sample_start
            ) * 1000

            for name, vector in features.items():

                feature_names = (
                    extractors[name].feature_names
                )

                if feature_names != (
                    references[name]["feature_columns"]
                ):
                    raise ValueError(
                        f"{name}: Training/test feature "
                        "ordering mismatch."
                    )

                record = {
                    "sample_id": sample_id,
                    "filename": row["filename"],
                    "class_name": row["class_name"],
                    "split": "test",
                    "original_sha256": row["original_sha256"],
                }

                record.update(
                    dict(
                        zip(
                            feature_names,
                            vector.tolist()
                        )
                    )
                )

                record["extraction_time_ms"] = (
                    extraction_time_ms
                )

                records[name].append(record)

            print(
                f"[{index + 1:03d}/{total:03d}] "
                f"{sample_id} | "
                f"{row['class_name']} | SUCCESS"
            )

        except Exception as error:

            raise RuntimeError(
                f"Test extraction failed for {sample_id}: "
                f"{error}"
            ) from error

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    return records, elapsed_seconds


# =====================================================
# SECTION 07: VALIDATE FINAL FEATURE MATRICES
# =====================================================

def validate_feature_matrices(
    records,
    references,
    metadata,
):
    """Validate dimensions, identity and numerical integrity."""

    validated = {}

    print("\n========== FINAL FEATURE VALIDATION ==========")

    for name, feature_records in records.items():

        dataframe = pd.DataFrame(feature_records)

        expected_columns = references[name]["columns"]

        # Match the exact original training CSV order.
        dataframe = dataframe[expected_columns]

        expected_features = EXPECTED_FEATURE_COUNTS[name]

        if dataframe.shape != (
            EXPECTED_SAMPLES,
            expected_features + 6
        ):
            raise ValueError(
                f"{name}: Unexpected output shape "
                f"{dataframe.shape}"
            )

        if dataframe["sample_id"].duplicated().any():
            raise ValueError(
                f"{name}: Duplicate sample IDs."
            )

        if dataframe["sample_id"].tolist() != (
            metadata["sample_id"].tolist()
        ):
            raise ValueError(
                f"{name}: Sample ordering mismatch."
            )

        if not dataframe["split"].eq("test").all():
            raise ValueError(
                f"{name}: Invalid partition."
            )

        numerical_features = dataframe[
            references[name]["feature_columns"]
        ].to_numpy(dtype=np.float64)

        if not np.isfinite(numerical_features).all():
            raise ValueError(
                f"{name}: Invalid numerical features."
            )

        validated[name] = dataframe

        print(
            f"{name}: {dataframe.shape} | PASSED"
        )

    # Confirm all feature families contain identical identities.
    reference_ids = validated["F01_COLOR"]["sample_id"].tolist()

    for name, dataframe in validated.items():

        if dataframe["sample_id"].tolist() != reference_ids:
            raise ValueError(
                f"{name}: Sample alignment failed."
            )

    print("\nAll three feature families are aligned.")

    return validated


# =====================================================
# SECTION 08: SAVE TEST FEATURE MATRICES
# =====================================================

def save_feature_matrices(validated):
    """Save validated CSV files and verify saved outputs."""

    print("\n========== SAVING TEST FEATURES ==========")

    summaries = {}

    for name, dataframe in validated.items():

        output_path = OUTPUT_PATHS[name]

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        dataframe.to_csv(
            output_path,
            index=False,
            float_format="%.12g"
        )

        # Reload saved output.
        saved = pd.read_csv(
            output_path,
            dtype={"sample_id": str}
        )

        if saved.shape != dataframe.shape:
            raise ValueError(
                f"{name}: Saved CSV dimensions mismatch."
            )

        if saved.columns.tolist() != (
            dataframe.columns.tolist()
        ):
            raise ValueError(
                f"{name}: Saved CSV schema mismatch."
            )

        if saved["sample_id"].tolist() != (
            dataframe["sample_id"].tolist()
        ):
            raise ValueError(
                f"{name}: Saved sample identities mismatch."
            )

        summaries[name] = {
            "samples": len(saved),
            "features": EXPECTED_FEATURE_COUNTS[name],
            "shape": list(saved.shape),
            "output": str(
                output_path.relative_to(PROJECT_ROOT)
            ),
            "status": "completed",
        }

        print(
            f"{name}: SAVED | "
            f"{saved.shape} | "
            f"{output_path}"
        )

    return summaries


# =====================================================
# SECTION 09: GENERATE EXECUTION SUMMARY
# =====================================================

def generate_summary(summaries, elapsed_seconds):
    """Save a reproducibility summary."""

    summary = {
        "experiment": "Independent Test Feature Extraction",
        "status": "completed",
        "partition": "test",
        "samples": EXPECTED_SAMPLES,
        "feature_families": summaries,
        "total_feature_families": len(summaries),
        "total_execution_seconds": elapsed_seconds,
        "training_data_modified": False,
        "pca_fitted_on_test": False,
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
            indent=4,
            ensure_ascii=False
        )

    print("\nExecution summary:", SUMMARY_PATH)


# =====================================================
# SECTION 10: MAIN EXECUTION
# =====================================================

def main():

    print("=" * 70)
    print("F01 + F02 + F04: INDEPENDENT TEST FEATURE EXTRACTION")
    print("=" * 70)

    metadata = load_test_metadata()

    extractors = initialize_extractors()

    references = load_training_references()

    records, elapsed_seconds = build_feature_records(
        metadata,
        extractors,
        references,
    )

    validated = validate_feature_matrices(
        records,
        references,
        metadata,
    )

    summaries = save_feature_matrices(
        validated
    )

    generate_summary(
        summaries,
        elapsed_seconds
    )

    print("\n" + "=" * 70)
    print("INDEPENDENT TEST FEATURE EXTRACTION COMPLETED")
    print("=" * 70)

    for name, result in summaries.items():

        print(
            f"{name}: "
            f"{result['samples']} samples, "
            f"{result['features']} features"
        )

    print("Total execution time:", round(elapsed_seconds, 2))

    print("\nRESULT: ALL TEST FEATURE FAMILIES PASSED.")


if __name__ == "__main__":
    main()
