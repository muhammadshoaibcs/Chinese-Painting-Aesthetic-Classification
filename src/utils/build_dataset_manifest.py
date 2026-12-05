
"""
Chinese Painting Aesthetic Classification

Phase 02: Clean Experimental Dataset Manifest

Purpose:
    Build a validated dataset manifest using original
    image records, metadata and manual duplicate decisions.

Original dataset: 497 images
Expected experimental dataset: 494 images

No original images are modified or deleted.
"""

# Import standard Python libraries.
from pathlib import Path
import hashlib
import json
import unicodedata

# Import data management library.
import pandas as pd


# =====================================================
# SECTION 01: PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

INVENTORY_PATH = METRICS_DIR / "dataset_inventory.csv"

CANDIDATES_PATH = (
    METRICS_DIR / "near_duplicate_candidates.csv"
)

REVIEW_PATH = (
    METRICS_DIR / "duplicate_review_decisions.json"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "CUC-2019"
    / "Paints Information.csv"
)

CLASS_MAPPING = {
    "Majestic": 1,
    "Tranquil": 2,
    "Vibrant": 3,
    "Elegant": 4,
    "Desolate": 5,
}

EXPECTED_COUNTS = {
    "Majestic": 111,
    "Tranquil": 53,
    "Vibrant": 185,
    "Elegant": 102,
    "Desolate": 43,
}


# =====================================================
# SECTION 02: UTILITY FUNCTIONS
# =====================================================

def normalize_filename(value):
    """Normalize filenames for reliable metadata matching."""

    return unicodedata.normalize(
        "NFC", str(value).strip()
    )


def calculate_sha256(file_path):
    """Calculate a reproducible file fingerprint."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(
            lambda: file.read(65536), b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


# =====================================================
# SECTION 03: LOAD INPUT DATA
# =====================================================

def load_inputs():
    """Load image inventory, metadata and review decisions."""

    inventory = pd.read_csv(
        INVENTORY_PATH,
        encoding="utf-8-sig"
    )

    metadata = pd.read_csv(
        METADATA_PATH,
        encoding="gb18030",
        dtype=str
    )

    candidates = pd.read_csv(
        CANDIDATES_PATH,
        encoding="utf-8-sig"
    )

    with open(
        REVIEW_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        reviews = json.load(file)

    return inventory, metadata, candidates, reviews


# =====================================================
# SECTION 04: VALIDATE MANUAL REVIEW
# =====================================================

def validate_reviews(inventory, candidates, reviews):
    """Verify that every candidate has a valid decision."""

    allowed_decisions = {
        "same_painting",
        "related_artwork",
        "different_painting"
    }

    assert len(reviews) == len(candidates) == 5

    assert len({
        review["pair_id"] for review in reviews
    }) == len(reviews)

    image_paths = set(inventory["relative_path"])

    expected_pairs = {
        (row.path_1, row.path_2): row
        for row in candidates.itertuples(index=False)
    }

    reviewed_pairs = {
        (review["path_1"], review["path_2"])
        for review in reviews
    }

    assert reviewed_pairs == set(expected_pairs)

    for review in reviews:

        assert review["review_status"] in allowed_decisions

        assert review["path_1"] in image_paths
        assert review["path_2"] in image_paths

        candidate = expected_pairs[
            (review["path_1"], review["path_2"])
        ]

        # Ensure the exported review matches the screening data.
        for field in [
            "image_1", "image_2",
            "class_1", "class_2",
            "phash_distance", "dhash_distance",
            "similarity_type"
        ]:

            assert review[field] == getattr(candidate, field)

        # Exact duplicates must be confirmed as the same image.
        if review["similarity_type"] == "exact_duplicate":

            assert review["review_status"] == "same_painting"

    print("Manual review validation: PASSED")


# =====================================================
# SECTION 05: DUPLICATE EXCLUSION POLICY
# =====================================================

def build_exclusions(reviews):
    """Create deterministic duplicate exclusion records."""

    exclusions = []

    for review in reviews:

        if review["review_status"] != "same_painting":
            continue

        # Prevent automatic exclusion of conflicting labels.
        if review["class_1"] != review["class_2"]:

            raise ValueError(
                "Cross-class duplicate requires resolution."
            )

        # Sort filenames to select the canonical image.
        paths = sorted(
            [review["path_1"], review["path_2"]],
            key=lambda path: Path(path).name
        )

        retained_path, excluded_path = paths

        # Distinguish exact and perceptual duplicates.
        reason = (
            "exact_duplicate_same_class"
            if review["similarity_type"] == "exact_duplicate"
            else "confirmed_near_duplicate_same_class"
        )

        exclusions.append({
            "pair_id": review["pair_id"],
            "retained_filename": Path(retained_path).name,
            "excluded_filename": Path(excluded_path).name,
            "retained_path": retained_path,
            "excluded_path": excluded_path,
            "class_name": review["class_1"],
            "exclusion_reason": reason,
            "phash_distance": review["phash_distance"],
            "dhash_distance": review["dhash_distance"],
            "review_notes": review["review_notes"],
        })

    exclusions = pd.DataFrame(exclusions)

    # Verify the expected number of excluded images.
    assert len(exclusions) == 3

    assert exclusions["excluded_path"].is_unique

    # Confirm that duplicate groups do not overlap.
    assert not (
        set(exclusions["retained_path"])
        & set(exclusions["excluded_path"])
    )

    return exclusions


# =====================================================
# SECTION 06: METADATA INTEGRATION
# =====================================================

def integrate_metadata(inventory, metadata):
    """Combine image records with original annotations."""

    inventory = inventory.copy()
    metadata = metadata.copy()

    inventory["match_key"] = inventory[
        "filename"
    ].apply(normalize_filename)

    metadata["match_key"] = metadata[
        "文件名"
    ].apply(normalize_filename)

    # Translate metadata column names.
    metadata = metadata.rename(columns={
        "作品名称": "painting_title",
        "作者": "artist",
        "美感类型": "metadata_class_id",
        "优势度评分": "dominance_score",
        "愉悦度评分": "pleasure_score",
        "唤醒度评分": "arousal_score",
    })

    metadata = metadata.drop(columns=["文件名"])

    merged = inventory.merge(
        metadata,
        on="match_key",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    assert (merged["_merge"] == "both").all()

    merged["class_id"] = merged[
        "class_name"
    ].map(CLASS_MAPPING)

    assert (
        merged["class_id"].astype(str)
        == merged["metadata_class_id"]
    ).all()

    merged = merged.drop(
        columns=["match_key", "_merge"]
    )

    print("Image-to-metadata validation: PASSED")

    return merged


# =====================================================
# SECTION 07: BUILD CLEAN MANIFEST
# =====================================================

def build_manifest(inventory, metadata, exclusions):
    """Create the final experimental image inventory."""

    assert len(inventory) == 497

    assert (inventory["status"] == "valid").all()

    assert inventory["relative_path"].is_unique

    # Integrate original image metadata.
    merged = integrate_metadata(
        inventory,
        metadata
    )

    # Remove redundant copies from the manifest only.
    excluded_paths = set(
        exclusions["excluded_path"]
    )

    manifest = merged[
        ~merged["relative_path"].isin(excluded_paths)
    ].copy()

    # Apply deterministic ordering.
    manifest = manifest.sort_values(
        ["class_id", "filename"]
    ).reset_index(drop=True)

    # Assign stable experimental sample identifiers.
    manifest.insert(
        0,
        "sample_id",
        [
            f"CUC-{index:04d}"
            for index in range(1, len(manifest) + 1)
        ]
    )

    # Preserve original aspect ratio.
    manifest["aspect_ratio"] = (
        manifest["width"] / manifest["height"]
    )

    return manifest


# =====================================================
# SECTION 08: FINAL INTEGRITY VALIDATION
# =====================================================

def validate_manifest(manifest):
    """Verify the clean experimental dataset."""

    assert len(manifest) == 494

    assert manifest["sample_id"].is_unique

    assert manifest["relative_path"].is_unique

    assert manifest["sha256"].is_unique

    actual_counts = {
        str(key): int(value)
        for key, value in
        manifest["class_name"].value_counts().items()
    }

    assert actual_counts == EXPECTED_COUNTS

    # Verify that every retained original file exists
    # and has not changed since the initial audit.
    for row in manifest.itertuples(index=False):

        image_path = PROJECT_ROOT / row.relative_path

        assert image_path.is_file(), image_path

        assert calculate_sha256(image_path) == row.sha256

    print("Manifest integrity validation: PASSED")

    return actual_counts


# =====================================================
# SECTION 09: MAIN EXECUTION
# =====================================================

def main():
    """Execute the complete manifest preparation pipeline."""

    print("=" * 60)
    print("CLEAN EXPERIMENTAL DATASET MANIFEST")
    print("=" * 60)

    # Load all required research artifacts.
    inventory, metadata, candidates, reviews = load_inputs()

    # Validate the manual review decisions.
    validate_reviews(inventory, candidates, reviews)

    # Build the duplicate exclusion records.
    exclusions = build_exclusions(reviews)

    # Construct the clean dataset manifest.
    manifest = build_manifest(
        inventory,
        metadata,
        exclusions
    )

    # Validate final dataset integrity.
    class_counts = validate_manifest(manifest)

    manifest_path = (
        PROCESSED_DIR / "dataset_manifest.csv"
    )

    exclusions_path = (
        METRICS_DIR / "dataset_exclusions.csv"
    )

    # Save the clean experimental inventory.
    manifest.to_csv(
        manifest_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Save all exclusion decisions.
    exclusions.to_csv(
        exclusions_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Generate the final quantitative summary.
    summary = {
        "dataset": "CUC-2019",
        "original_metadata_records": len(metadata),
        "original_images": len(inventory),
        "reviewed_candidate_pairs": len(reviews),
        "excluded_exact_duplicates": 1,
        "excluded_near_duplicates": 2,
        "total_excluded_images": len(exclusions),
        "experimental_images": len(manifest),
        "unique_sha256_hashes": int(
            manifest["sha256"].nunique()
        ),
        "class_distribution": class_counts,
        "retention_percentage": round(
            len(manifest) / len(inventory) * 100,
            4
        ),
        "selection_policy": "lexicographical_filename",
        "original_images_deleted": 0,
        "manifest_sha256": calculate_sha256(
            manifest_path
        ),
        "review_sha256": calculate_sha256(
            REVIEW_PATH
        ),
    }

    summary_path = (
        METRICS_DIR / "dataset_manifest_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== EXCLUDED IMAGES ==========")

    print(exclusions[
        [
            "pair_id",
            "retained_filename",
            "excluded_filename",
            "exclusion_reason"
        ]
    ].to_string(index=False))

    print("\n========== MANIFEST SUMMARY ==========")

    print(json.dumps(summary, indent=4))

    print("\nDataset manifest created successfully.")


if __name__ == "__main__":
    main()
