
"""
Chinese Painting Aesthetic Classification

Phase 03: Full Dataset Batch Preprocessing

Experiment:
    PRE-03 | 512 x 512

Purpose:
    Process the frozen CUC-2019 dataset reproducibly.

Processing:
    1. Verify original dataset manifests.
    2. Verify original image SHA256 fingerprints.
    3. Apply the PRE-03 preprocessing pipeline.
    4. Generate RGB, HSV and grayscale representations.
    5. Generate binary valid-pixel masks.
    6. Save lossless PNG files.
    7. Generate per-image metadata.
    8. Calculate output SHA256 fingerprints.
    9. Generate processing and failure reports.
    10. Perform final dataset integrity verification.

Execution:
    python -m src.preprocessing.batch_preprocessing train
    python -m src.preprocessing.batch_preprocessing test
    python -m src.preprocessing.batch_preprocessing audit
"""

# =====================================================
# SECTION 01: IMPORT LIBRARIES
# =====================================================

# Standard Python libraries.
import argparse
import hashlib
import json
import time

from pathlib import Path

# Scientific and data processing libraries.
import numpy as np
import pandas as pd

# Image storage library.
from PIL import Image

# Existing project preprocessing implementation.
from src.preprocessing.image_preprocessor import (
    ImagePreprocessor
)


# =====================================================
# SECTION 02: PROJECT PATHS AND CONSTANTS
# =====================================================

# Identify the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Original dataset directory.
DATASET_DIR = PROJECT_ROOT / "datasets"

# Processed dataset directory.
PROCESSED_DIR = DATASET_DIR / "processed"

# Output image directories.
IMAGE_OUTPUT_DIR = PROCESSED_DIR / "images"

# Output metadata directory.
METADATA_DIR = PROCESSED_DIR / "metadata"

# Processed manifest directory.
MANIFEST_DIR = PROCESSED_DIR / "manifests"

# Research output directories.
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

FIGURES_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "preprocessing_batch"
)

# Frozen source manifests.
TRAIN_MANIFEST = PROCESSED_DIR / "train_manifest.csv"

TEST_MANIFEST = PROCESSED_DIR / "test_manifest.csv"

# Central production configuration.
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

# Frozen PRE-03 configuration fingerprint.
CONFIG_FINGERPRINT = (
    "82f6ae1b0e13b05d4f85037a361c68406ddb248ce989371ae0bd28aed348550c"
)

# Expected production dimensions.
TARGET_WIDTH = 512

TARGET_HEIGHT = 512

# Expected dataset sizes.
EXPECTED_COUNTS = {
    "train": 395,
    "test": 99
}

# Original aesthetic categories.
CLASS_ORDER = [
    "Majestic",
    "Tranquil",
    "Vibrant",
    "Elegant",
    "Desolate"
]

# Output representations.
REPRESENTATIONS = [
    "rgb",
    "hsv",
    "grayscale",
    "masks"
]


# =====================================================
# SECTION 03: SHA256 UTILITIES
# =====================================================

def calculate_sha256(file_path):
    """
    Calculate the SHA256 fingerprint of a file.

    Large files are read in chunks to avoid
    unnecessary memory consumption.
    """

    digest = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


# =====================================================
# SECTION 04: CONFIGURATION VALIDATION
# =====================================================

def verify_configuration():
    """
    Verify that the production configuration
    matches the frozen PRE-03 fingerprint.
    """

    if not CONFIG_PATH.is_file():

        raise FileNotFoundError(CONFIG_PATH)

    actual_hash = calculate_sha256(CONFIG_PATH)

    if actual_hash != CONFIG_FINGERPRINT:

        raise ValueError(
            "PRE-03 configuration fingerprint mismatch. "
            "Processing has been stopped."
        )

    # Initialize the production preprocessor.
    processor = ImagePreprocessor(CONFIG_PATH)

    # Verify target dimensions.
    if processor.target_width != TARGET_WIDTH:

        raise ValueError("Incorrect production width.")

    if processor.target_height != TARGET_HEIGHT:

        raise ValueError("Incorrect production height.")

    return processor, actual_hash


# =====================================================
# SECTION 05: CREATE OUTPUT DIRECTORIES
# =====================================================

def create_output_directories():
    """
    Create separate directories for training
    and testing image representations.
    """

    for split in ["train", "test"]:

        for representation in REPRESENTATIONS:

            output_path = (
                IMAGE_OUTPUT_DIR
                / split
                / representation
            )

            output_path.mkdir(
                parents=True,
                exist_ok=True
            )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MANIFEST_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# =====================================================
# SECTION 06: LOAD FROZEN DATASET MANIFEST
# =====================================================

def load_manifest(split):
    """
    Load the original train or test manifest.

    The frozen sample assignments are never modified.
    """

    if split == "train":

        manifest_path = TRAIN_MANIFEST

    elif split == "test":

        manifest_path = TEST_MANIFEST

    else:

        raise ValueError("Unsupported dataset partition.")

    if not manifest_path.is_file():

        raise FileNotFoundError(manifest_path)

    manifest = pd.read_csv(
        manifest_path,
        encoding="utf-8-sig"
    )

    # Required manifest columns.
    required_columns = {
        "sample_id",
        "filename",
        "relative_path",
        "class_name",
        "sha256",
        "split"
    }

    missing_columns = (
        required_columns - set(manifest.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Missing manifest columns: {missing_columns}"
        )

    # Verify sample identifiers.
    if manifest["sample_id"].duplicated().any():

        raise ValueError(
            f"Duplicate sample IDs in {split} manifest."
        )

    # Verify source image paths.
    if manifest["relative_path"].duplicated().any():

        raise ValueError(
            f"Duplicate image paths in {split} manifest."
        )

    # Verify partition assignments.
    if not (manifest["split"] == split).all():

        raise ValueError(
            f"Unexpected split assignment in {split}."
        )

    # Verify class names.
    if not set(manifest["class_name"]).issubset(
        set(CLASS_ORDER)
    ):

        raise ValueError("Unknown aesthetic category.")

    # Verify expected partition size.
    expected = EXPECTED_COUNTS[split]

    if len(manifest) != expected:

        raise ValueError(
            f"Expected {expected} {split} images, "
            f"found {len(manifest)}."
        )

    return manifest


# =====================================================
# SECTION 07: VALIDATE PREPROCESSING OUTPUTS
# =====================================================

def validate_arrays(result, processor):
    """
    Validate dimensions, data types and mask integrity
    before saving the generated image representations.
    """

    rgb = result["rgb"]

    hsv = result["hsv"]

    grayscale = result["grayscale"]

    mask = result["mask"]

    # Expected image dimensions.
    expected_rgb = (
        TARGET_HEIGHT,
        TARGET_WIDTH,
        3
    )

    expected_gray = (
        TARGET_HEIGHT,
        TARGET_WIDTH
    )

    # Validate dimensions.
    assert rgb.shape == expected_rgb

    assert hsv.shape == expected_rgb

    assert grayscale.shape == expected_gray

    assert mask.shape == expected_gray

    # Validate data types.
    for array in [rgb, hsv, grayscale, mask]:

        assert array.dtype == np.uint8

    # Validate binary mask values.
    assert np.isin(mask, [0, 1]).all()

    # Validate valid painting pixels.
    assert mask.sum() > 0

    # Validate padding pixels.
    assert np.all(
        rgb[mask == 0] == processor.padding_value
    )

    # Validate HSV and grayscale padding.
    assert np.all(hsv[mask == 0] == 0)

    assert np.all(grayscale[mask == 0] == 0)


# =====================================================
# SECTION 08: SAVE LOSSLESS PNG REPRESENTATIONS
# =====================================================

def save_image(array, output_path, representation):
    """
    Save an image as a lossless PNG.

    HSV:
        Stored as a three-channel PNG container.
        Channel values remain HSV values.
        They must not be interpreted as RGB.

    Mask:
        Stored with original binary values 0 and 1.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Convert NumPy arrays into PNG-compatible images.
    if representation in ["rgb", "hsv"]:

        image = Image.fromarray(
            array.astype(np.uint8)
        )

    else:

        image = Image.fromarray(
            array.astype(np.uint8)
        )

    # Save without lossy compression.
    image.save(
        output_path,
        format="PNG",
        compress_level=6
    )

    # Verify saved dimensions and channel values.
    with Image.open(output_path) as saved:

        saved.load()

        if saved.size != (
            TARGET_WIDTH,
            TARGET_HEIGHT
        ):

            raise ValueError(
                f"Incorrect saved dimensions: {output_path}"
            )

        reconstructed = np.array(saved)

        if not np.array_equal(
            reconstructed,
            array
        ):

            raise ValueError(
                f"Saved pixel values changed: {output_path}"
            )

    return calculate_sha256(output_path)


# =====================================================
# SECTION 09: PROCESS ONE PAINTING
# =====================================================

def process_single_image(
    sample,
    split,
    processor
):
    """
    Process one original painting.

    Verify source integrity, execute preprocessing,
    save four representations and record metadata.
    """

    # Resolve the original image path.
    source_path = (
        PROJECT_ROOT
        / sample["relative_path"]
    )

    if not source_path.is_file():

        raise FileNotFoundError(source_path)

    # Verify the original image SHA256.
    source_hash = calculate_sha256(source_path)

    if source_hash != sample["sha256"]:

        raise ValueError(
            f"Original image hash mismatch: "
            f"{sample['sample_id']}"
        )

    # Execute the complete preprocessing pipeline.
    start_time = time.perf_counter()

    result = processor.preprocess_image(
        source_path
    )

    processing_time = (
        time.perf_counter() - start_time
    ) * 1000

    # Validate the preprocessing arrays.
    validate_arrays(
        result,
        processor
    )

    sample_id = sample["sample_id"]

    # Map image representations to output arrays.
    representations = {
        "rgb": result["rgb"],
        "hsv": result["hsv"],
        "grayscale": result["grayscale"],
        "masks": result["mask"]
    }

    output_hashes = {}

    output_paths = {}

    # Save each image representation.
    for representation, array in representations.items():

        output_path = (
            IMAGE_OUTPUT_DIR
            / split
            / representation
            / f"{sample_id}.png"
        )

        output_hash = save_image(
            array,
            output_path,
            representation
        )

        output_hashes[representation] = output_hash

        output_paths[representation] = str(
            output_path.relative_to(PROJECT_ROOT)
        )

    # Generate the per-image metadata record.
    metadata = {
        "sample_id": sample_id,
        "filename": sample["filename"],
        "class_name": sample["class_name"],
        "split": split,

        # Original image integrity.
        "original_sha256": source_hash,

        # Preprocessing parameters.
        **result["metadata"],

        # Execution information.
        "processing_time_ms": processing_time,

        # Output fingerprints.
        "rgb_sha256": output_hashes["rgb"],
        "hsv_sha256": output_hashes["hsv"],
        "grayscale_sha256": output_hashes["grayscale"],
        "mask_sha256": output_hashes["masks"],

        # Output locations.
        "rgb_path": output_paths["rgb"],
        "hsv_path": output_paths["hsv"],
        "grayscale_path": output_paths["grayscale"],
        "mask_path": output_paths["masks"],

        # Representation semantics.
        "hsv_channel_semantics": "HSV",
        "mask_encoding": "uint8_binary_0_1",

        "status": "success",
        "error": ""
    }

    return metadata


# =====================================================
# SECTION 10: PROCESS COMPLETE PARTITION
# =====================================================

def process_partition(split, overwrite=False):
    """
    Process the complete training or testing partition.

    Processing is sequential and CPU-friendly.
    """

    print("=" * 65)

    print(f"PRE-03 BATCH PREPROCESSING: {split.upper()}")

    print("=" * 65)

    # Verify the frozen configuration.
    processor, config_hash = verify_configuration()

    # Load the original frozen manifest.
    manifest = load_manifest(split)

    # Identify existing partition outputs.
    metadata_path = (
        METADATA_DIR
        / f"{split}_preprocessing_metadata.csv"
    )

    processed_manifest_path = (
        MANIFEST_DIR
        / f"{split}_preprocessed_manifest.csv"
    )

    summary_path = (
        METRICS_DIR
        / f"{split}_preprocessing_summary.json"
    )

    failure_path = (
        METRICS_DIR
        / f"{split}_preprocessing_failures.csv"
    )

    existing_outputs = [
        metadata_path,
        processed_manifest_path,
        summary_path
    ]

    if not overwrite:

        for path in existing_outputs:

            if path.exists():

                raise FileExistsError(
                    f"Existing experiment output: {path}\n"
                    "Use --overwrite only after reviewing "
                    "the previous experiment."
                )

    # Start the processing timer.
    start_time = time.perf_counter()

    results = []

    failures = []

    total = len(manifest)

    # Process every painting independently.
    for index, (_, sample) in enumerate(
        manifest.iterrows(),
        start=1
    ):

        try:

            record = process_single_image(
                sample,
                split,
                processor
            )

            results.append(record)

            print(
                f"[{index:03d}/{total}] "
                f"{sample['sample_id']} | "
                f"{sample['class_name']} | "
                f"SUCCESS"
            )

        except Exception as error:

            failures.append({
                "sample_id": sample["sample_id"],
                "filename": sample["filename"],
                "class_name": sample["class_name"],
                "split": split,
                "error": str(error)
            })

            print(
                f"[{index:03d}/{total}] "
                f"{sample['sample_id']} | FAILED | "
                f"{error}"
            )

    elapsed = time.perf_counter() - start_time

    # Convert successful records into a DataFrame.
    results_df = pd.DataFrame(results)

    # Save per-image metadata.
    results_df.to_csv(
        metadata_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Merge processing metadata with the frozen manifest.
    # The original source manifest is never modified.
    processed_manifest = manifest.merge(
        results_df,
        on=[
            "sample_id",
            "filename",
            "class_name",
            "split"
        ],
        how="left",
        validate="one_to_one",
        suffixes=("_source", "_processed")
    )

    processed_manifest.to_csv(
        processed_manifest_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Save failures separately.
    failure_df = pd.DataFrame(
        failures,
        columns=[
            "sample_id",
            "filename",
            "class_name",
            "split",
            "error"
        ]
    )

    failure_df.to_csv(
        failure_path,
        index=False,
        encoding="utf-8-sig"
    )

    successful = len(results)

    failed = len(failures)

    # Calculate class-wise processing statistics.
    if successful:

        class_distribution = (
            results_df["class_name"]
            .value_counts()
            .reindex(CLASS_ORDER, fill_value=0)
            .to_dict()
        )

        mean_processing_time = float(
            results_df["processing_time_ms"].mean()
        )

        mean_valid_pixels = float(
            results_df["valid_pixel_percentage"].mean()
        )

        mean_padding_pixels = float(
            results_df["padding_percentage"].mean()
        )

    else:

        class_distribution = {}

        mean_processing_time = None

        mean_valid_pixels = None

        mean_padding_pixels = None

    # Generate the partition summary.
    summary = {
        "experiment": "PRE-03",
        "dataset": "CUC-2019",
        "split": split,
        "expected_images": total,
        "successful_images": successful,
        "failed_images": failed,
        "success_percentage": (
            successful / total * 100
        ),
        "generated_png_files": successful * 4,
        "target_width": TARGET_WIDTH,
        "target_height": TARGET_HEIGHT,
        "mean_processing_time_ms": mean_processing_time,
        "mean_valid_pixel_percentage": mean_valid_pixels,
        "mean_padding_percentage": mean_padding_pixels,
        "elapsed_seconds": elapsed,
        "configuration_sha256": config_hash,
        "class_distribution": class_distribution,
        "status": (
            "completed"
            if failed == 0 and successful == total
            else "incomplete"
        )
    }

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n========== PARTITION SUMMARY ==========")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    # Stop if any painting failed.
    if failed > 0:

        raise RuntimeError(
            f"{failed} paintings failed. "
            "Inspect the failure report."
        )

    if successful != total:

        raise RuntimeError(
            "Processed count does not match expected count."
        )

    print(
        f"\n{split.upper()} PREPROCESSING: PASSED"
    )

    return summary


# =====================================================
# SECTION 11: FINAL INTEGRITY AUDIT
# =====================================================

def audit_dataset():
    """
    Verify all processed training and testing images.

    Checks:
        1. Frozen manifest completeness.
        2. Processed sample identifiers.
        3. Original image hashes.
        4. Output image hashes.
        5. Output dimensions.
        6. RGB, HSV and grayscale channel shapes.
        7. Binary mask values.
        8. Train/test separation.
    """

    print("=" * 65)

    print("FINAL PREPROCESSING INTEGRITY AUDIT")

    print("=" * 65)

    audit_records = []

    all_train_ids = set()

    all_test_ids = set()

    for split in ["train", "test"]:

        # Load frozen original manifest.
        source = load_manifest(split)

        # Load generated preprocessing manifest.
        processed_path = (
            MANIFEST_DIR
            / f"{split}_preprocessed_manifest.csv"
        )

        if not processed_path.is_file():

            raise FileNotFoundError(processed_path)

        processed = pd.read_csv(
            processed_path,
            encoding="utf-8-sig"
        )

        if len(processed) != len(source):

            raise ValueError(
                f"Manifest record count mismatch: {split}"
            )

        # Verify sample identity and order-independent membership.
        if set(processed["sample_id"]) != set(source["sample_id"]):

            raise ValueError(
                f"Sample ID mismatch: {split}"
            )

        if processed["sample_id"].duplicated().any():

            raise ValueError(
                f"Duplicate processed sample IDs: {split}"
            )

        # Verify each processed image.
        for _, row in processed.iterrows():

            sample_id = row["sample_id"]

            source_row = source.loc[
                source["sample_id"] == sample_id
            ].iloc[0]

            # Verify original image.
            source_path = (
                PROJECT_ROOT
                / source_row["relative_path"]
            )

            if calculate_sha256(source_path) != source_row["sha256"]:

                raise ValueError(
                    f"Original image integrity failure: {sample_id}"
                )

            # Verify four generated representations.
            for representation in REPRESENTATIONS:

                path_column = f"{representation[:-1] if representation == 'masks' else representation}_path"

                hash_column = f"{representation[:-1] if representation == 'masks' else representation}_sha256"

                output_path = (
                    PROJECT_ROOT
                    / row[path_column]
                )

                if not output_path.is_file():

                    raise FileNotFoundError(output_path)

                # Verify generated file SHA256.
                actual_hash = calculate_sha256(
                    output_path
                )

                if actual_hash != row[hash_column]:

                    raise ValueError(
                        f"Output SHA256 mismatch: "
                        f"{sample_id}/{representation}"
                    )

                # Verify image dimensions.
                with Image.open(output_path) as image:

                    image.load()

                    if image.size != (
                        TARGET_WIDTH,
                        TARGET_HEIGHT
                    ):

                        raise ValueError(
                            f"Incorrect dimensions: {output_path}"
                        )

                    array = np.array(image)

                # Verify channel representation.
                if representation in ["rgb", "hsv"]:

                    if array.shape != (
                        TARGET_HEIGHT,
                        TARGET_WIDTH,
                        3
                    ):

                        raise ValueError(
                            f"Incorrect color dimensions: {output_path}"
                        )

                else:

                    if array.shape != (
                        TARGET_HEIGHT,
                        TARGET_WIDTH
                    ):

                        raise ValueError(
                            f"Incorrect grayscale dimensions: {output_path}"
                        )

                # Verify binary mask values.
                if representation == "masks":

                    if not np.isin(array, [0, 1]).all():

                        raise ValueError(
                            f"Invalid mask values: {output_path}"
                        )

            audit_records.append({
                "sample_id": sample_id,
                "split": split,
                "class_name": row["class_name"],
                "integrity_status": "passed"
            })

        if split == "train":

            all_train_ids = set(source["sample_id"])

        else:

            all_test_ids = set(source["sample_id"])

        print(
            f"{split.upper()}: "
            f"{len(processed)} records verified."
        )

    # Verify train/test separation.
    overlap = all_train_ids.intersection(
        all_test_ids
    )

    if overlap:

        raise ValueError(
            f"Train/test leakage detected: {overlap}"
        )

    # Verify complete dataset.
    audit_df = pd.DataFrame(audit_records)

    if len(audit_df) != 494:

        raise ValueError(
            f"Expected 494 records; found {len(audit_df)}."
        )

    # Save the integrity report.
    report_path = (
        METRICS_DIR
        / "preprocessing_integrity_report.csv"
    )

    audit_df.to_csv(
        report_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Generate final summary.
    final_summary = {
        "experiment": "PRE-03",
        "dataset": "CUC-2019",
        "total_images": len(audit_df),
        "training_images": len(all_train_ids),
        "testing_images": len(all_test_ids),
        "generated_png_files": len(audit_df) * 4,
        "train_test_overlap": len(overlap),
        "integrity_verified": True,
        "configuration_sha256": verify_configuration()[1],
        "status": "passed"
    }

    with open(
        METRICS_DIR / "preprocessing_batch_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_summary,
            file,
            indent=4
        )

    print("\n========== FINAL DATASET SUMMARY ==========")

    print(
        json.dumps(
            final_summary,
            indent=4
        )
    )

    print("\nFINAL PREPROCESSING AUDIT: PASSED")


# =====================================================
# SECTION 12: COMMAND-LINE INTERFACE
# =====================================================

def main():
    """Execute the requested batch-processing operation."""

    parser = argparse.ArgumentParser(
        description="PRE-03 CUC-2019 batch preprocessing"
    )

    parser.add_argument(
        "mode",
        choices=["train", "test", "audit"],
        help="Select training, testing or integrity audit."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of existing partition outputs."
    )

    args = parser.parse_args()

    # Create required directories.
    create_output_directories()

    # Verify configuration before processing.
    verify_configuration()

    if args.mode == "train":

        process_partition(
            "train",
            overwrite=args.overwrite
        )

    elif args.mode == "test":

        process_partition(
            "test",
            overwrite=args.overwrite
        )

    elif args.mode == "audit":

        audit_dataset()


# =====================================================
# SECTION 13: PROGRAM ENTRY POINT
# =====================================================

if __name__ == "__main__":

    main()
