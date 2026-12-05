
"""
Chinese Painting Aesthetic Classification
Phase 02: Dataset Integrity and Metadata Analysis

Purpose:
    Verify original dataset images, class distributions,
    image characteristics and exact file duplicates.

Input:
    datasets/raw/CUC-2019/

Output:
    Dataset inventory, audit summary and research charts.
"""

# Import standard Python libraries.
from pathlib import Path
import hashlib
import json
from collections import Counter

# Import third-party scientific libraries.
import pandas as pd
from PIL import Image

# Use a non-interactive backend for saving charts.
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# =========================================================
# SECTION 01: PROJECT PATHS
# =========================================================

# Automatically identify the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Define the original dataset directory.
DATASET_DIR = PROJECT_ROOT / "datasets" / "raw" / "CUC-2019"

# Define output directories.
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

# Create output directories if they do not exist.
METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# SECTION 02: ORIGINAL AESTHETIC CATEGORIES
# =========================================================

# Preserve original Chinese labels and published counts.
CLASS_MAPPING = {
    "1-气势美": ("Majestic", 111),
    "2-清幽美": ("Tranquil", 53),
    "3-生机美": ("Vibrant", 187),
    "4-雅致美": ("Elegant", 103),
    "5-萧瑟美": ("Desolate", 43),
}

# Define supported image extensions.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# =========================================================
# SECTION 03: FILE HASH GENERATION
# =========================================================

def calculate_sha256(file_path):
    """
    Generate a SHA-256 fingerprint for a file.

    Identical file contents produce identical hashes.
    """

    sha256 = hashlib.sha256()

    # Read the file in small blocks to reduce memory usage.
    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            sha256.update(block)

    return sha256.hexdigest()


# =========================================================
# SECTION 04: IMAGE INTEGRITY VERIFICATION
# =========================================================

def inspect_image(image_path, original_label, english_label):
    """
    Verify image readability and collect image metadata.
    """

    record = {
        "filename": image_path.name,
        "relative_path": image_path.relative_to(
            PROJECT_ROOT
        ).as_posix(),
        "original_label": original_label,
        "class_name": english_label,
        "width": None,
        "height": None,
        "color_mode": None,
        "image_format": None,
        "file_size_bytes": None,
        "sha256": None,
        "status": "valid",
        "error": "",
    }

    try:
        # Record file size.
        record["file_size_bytes"] = image_path.stat().st_size

        # Calculate exact file fingerprint.
        record["sha256"] = calculate_sha256(image_path)

        # Check image file integrity.
        with Image.open(image_path) as image:
            image.verify()

        # Reopen and fully decode the image.
        with Image.open(image_path) as image:
            image.load()

            # Extract image characteristics.
            record["width"] = image.width
            record["height"] = image.height
            record["color_mode"] = image.mode
            record["image_format"] = image.format

    except Exception as error:
        # Record unreadable or corrupted images.
        record["status"] = "invalid"
        record["error"] = str(error)

    return record


# =========================================================
# SECTION 05: DATASET INVENTORY
# =========================================================

def scan_dataset():
    """
    Scan all five aesthetic categories.
    """

    records = []

    # Stop if the dataset directory does not exist.
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(DATASET_DIR)

    for folder_name, class_info in CLASS_MAPPING.items():

        english_label, expected_count = class_info
        class_dir = DATASET_DIR / folder_name

        if not class_dir.is_dir():
            raise FileNotFoundError(class_dir)

        # Collect supported image files.
        image_files = sorted(
            path for path in class_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(
            f"Scanning {english_label}: "
            f"{len(image_files)} images "
            f"(expected: {expected_count})"
        )

        # Inspect every image.
        for image_path in image_files:
            record = inspect_image(
                image_path,
                folder_name,
                english_label
            )
            records.append(record)

    if not records:
        raise RuntimeError("No dataset images found.")

    return pd.DataFrame(records)


# =========================================================
# SECTION 06: DUPLICATE DETECTION
# =========================================================

def detect_duplicates(dataframe):
    """
    Identify exact byte-identical image files.

    This does not detect visually similar images.
    """

    # Exclude files without successfully calculated hashes.
    hashed = dataframe[dataframe["sha256"].notna()]

    # Count repeated file fingerprints.
    hash_counts = Counter(hashed["sha256"])

    duplicate_hashes = {
        value for value, count in hash_counts.items()
        if count > 1
    }

    # Return every file belonging to a duplicate group.
    duplicates = hashed[
        hashed["sha256"].isin(duplicate_hashes)
    ].sort_values("sha256")

    return duplicates


# =========================================================
# SECTION 07: ORIGINAL METADATA INSPECTION
# =========================================================

def inspect_original_metadata():
    """
    Inspect the original CSV without modifying its contents.
    """

    metadata_path = DATASET_DIR / "Paints Information.csv"

    if not metadata_path.exists():
        return {"status": "missing"}

    # Try common encodings used for Chinese CSV files.
    for encoding in ["utf-8-sig", "gb18030"]:

        try:
            metadata = pd.read_csv(
                metadata_path,
                encoding=encoding
            )

            print("\nOriginal metadata columns:")
            print(metadata.columns.tolist())

            return {
                "status": "loaded",
                "encoding": encoding,
                "rows": len(metadata),
                "columns": metadata.columns.tolist(),
            }

        except (UnicodeError, pd.errors.ParserError):
            continue

    return {"status": "unable_to_parse"}


# =========================================================
# SECTION 08: RESEARCH VISUALIZATIONS
# =========================================================

def generate_visualizations(dataframe):
    """
    Generate class distribution and image dimension charts.
    """

    labels = [
        info[0] for info in CLASS_MAPPING.values()
    ]

    counts = dataframe["class_name"].value_counts()
    counts = counts.reindex(labels, fill_value=0)

    colors = [
        "#527CA5",
        "#589E91",
        "#C79A47",
        "#9479AD",
        "#85858A",
    ]

    # Chart 1: Aesthetic class distribution.
    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        counts.index,
        counts.values,
        color=colors
    )

    ax.bar_label(bars, padding=4)
    ax.set_title("CUC-2019 Aesthetic Class Distribution")
    ax.set_xlabel("Aesthetic Category")
    ax.set_ylabel("Number of Paintings")
    ax.set_ylim(0, max(counts.values) * 1.15)
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "dataset_class_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Select successfully decoded images.
    valid = dataframe[dataframe["status"] == "valid"]

    if valid.empty:
        return

    # Chart 2: Original image dimensions.
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        valid["width"],
        valid["height"],
        alpha=0.5,
        color="#527CA5"
    )

    ax.set_title("Original Painting Image Dimensions")
    ax.set_xlabel("Image Width (pixels)")
    ax.set_ylabel("Image Height (pixels)")
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "dataset_image_dimensions.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# =========================================================
# SECTION 09: MAIN EXECUTION
# =========================================================

def main():
    """
    Execute the complete dataset integrity audit.
    """

    print("=" * 60)
    print("CUC-2019 DATASET INTEGRITY AUDIT")
    print("=" * 60)

    # Scan the original dataset.
    dataframe = scan_dataset()

    # Separate valid and invalid images.
    valid = dataframe[dataframe["status"] == "valid"]
    invalid = dataframe[dataframe["status"] == "invalid"]

    # Detect exact file duplicates.
    duplicates = detect_duplicates(dataframe)

    # Inspect original metadata.
    metadata_info = inspect_original_metadata()

    # Save the complete image inventory.
    dataframe.to_csv(
        METRICS_DIR / "dataset_inventory.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Save invalid image records.
    invalid.to_csv(
        METRICS_DIR / "invalid_images.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Save exact duplicate image records.
    duplicates.to_csv(
        METRICS_DIR / "duplicate_images.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Compare actual and published class counts.
    class_summary = {}

    for folder_name, class_info in CLASS_MAPPING.items():

        label, expected = class_info

        actual = int(
            (dataframe["class_name"] == label).sum()
        )

        class_summary[label] = {
            "expected": expected,
            "actual": actual,
            "match": actual == expected,
        }

    # Identify duplicate groups with conflicting labels.
    cross_class_groups = int(
        (
            duplicates.groupby("sha256")[
                "class_name"
            ].nunique() > 1
        ).sum()
    )

    # Prepare the audit summary.
    summary = {
        "dataset": "CUC-2019",
        "expected_images": 497,
        "total_images": len(dataframe),
        "valid_images": len(valid),
        "invalid_images": len(invalid),
        "duplicate_files": len(duplicates),
        "duplicate_groups": int(
            duplicates["sha256"].nunique()
        ),
        "cross_class_duplicate_groups": cross_class_groups,
        "class_distribution": class_summary,
        "color_modes": {
            str(key): int(value)
            for key, value in
            valid["color_mode"].value_counts().items()
        },
        "original_metadata": metadata_info,
    }

    # Calculate image dimension statistics.
    if not valid.empty:
        summary["image_dimensions"] = {
            "minimum_width": int(valid["width"].min()),
            "maximum_width": int(valid["width"].max()),
            "mean_width": round(float(valid["width"].mean()), 2),
            "minimum_height": int(valid["height"].min()),
            "maximum_height": int(valid["height"].max()),
            "mean_height": round(float(valid["height"].mean()), 2),
        }

    # Save the summary in JSON format.
    with open(
        METRICS_DIR / "dataset_audit_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Generate research figures.
    generate_visualizations(dataframe)

    # Display final audit results.
    print("\n" + "=" * 60)
    print("DATASET AUDIT RESULTS")
    print("=" * 60)

    print(json.dumps(summary, indent=4, ensure_ascii=False))

    print("\nAudit completed successfully.")
    print(f"Metrics directory: {METRICS_DIR}")
    print(f"Figures directory: {FIGURES_DIR}")


# Execute only when this script is run directly.
if __name__ == "__main__":
    main()
