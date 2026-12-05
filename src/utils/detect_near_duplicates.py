
"""
Chinese Painting Aesthetic Classification

Phase 02: Perceptual Near-Duplicate Detection

Algorithms:
    1. Perceptual Hash (pHash)
    2. Difference Hash (dHash)
    3. Hamming Distance

Purpose:
    Identify visually similar painting candidates
    before training and testing dataset splitting.
"""

# Import standard Python libraries.
from pathlib import Path
from itertools import combinations
import json

# Import scientific libraries.
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from tqdm import tqdm


# =====================================================
# SECTION 01: PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

INVENTORY_PATH = METRICS_DIR / "dataset_inventory.csv"

# Set provisional Hamming distance thresholds.
STRONG_THRESHOLD = 5
POSSIBLE_THRESHOLD = 10


# =====================================================
# SECTION 02: PERCEPTUAL HASH
# =====================================================

def calculate_phash(image_path):
    """
    Generate a 64-bit perceptual hash using DCT.

    DCT extracts the low-frequency visual information
    representing the overall structure of an image.
    """

    # Convert the image to grayscale and resize.
    with Image.open(image_path) as image:

        image = image.convert("L")

        image = image.resize(
            (32, 32),
            Image.Resampling.LANCZOS
        )

        pixels = np.asarray(image, dtype=np.float64)

    # Apply two-dimensional discrete cosine transform.
    coefficients = dctn(pixels, norm="ortho")

    # Retain the top-left low-frequency coefficients.
    low_frequency = coefficients[:8, :8]

    # Exclude the DC coefficient from median calculation.
    median_value = np.median(
        low_frequency.flatten()[1:]
    )

    # Convert coefficients into binary values.
    hash_bits = low_frequency > median_value

    # Return a flattened 64-bit fingerprint.
    return hash_bits.flatten()


# =====================================================
# SECTION 03: DIFFERENCE HASH
# =====================================================

def calculate_dhash(image_path):
    """
    Generate a 64-bit difference hash.

    dHash compares the brightness of neighboring pixels.
    """

    with Image.open(image_path) as image:

        # Convert image to grayscale.
        image = image.convert("L")

        # Nine columns produce eight comparisons.
        image = image.resize(
            (9, 8),
            Image.Resampling.LANCZOS
        )

        pixels = np.asarray(image)

    # Compare neighboring horizontal pixels.
    differences = pixels[:, 1:] > pixels[:, :-1]

    # Return a flattened 64-bit fingerprint.
    return differences.flatten()


# =====================================================
# SECTION 04: HAMMING DISTANCE
# =====================================================

def hamming_distance(hash_a, hash_b):
    """
    Count the number of differing fingerprint bits.
    """

    return int(np.count_nonzero(hash_a != hash_b))


# =====================================================
# SECTION 05: HASH GENERATION
# =====================================================

def generate_hashes(inventory):
    """
    Calculate pHash and dHash for every valid image.
    """

    records = []

    for row in tqdm(
        inventory.itertuples(index=False),
        total=len(inventory),
        desc="Generating perceptual hashes"
    ):

        image_path = PROJECT_ROOT / row.relative_path

        records.append({
            "filename": row.filename,
            "relative_path": row.relative_path,
            "class_name": row.class_name,
            "sha256": row.sha256,
            "phash": calculate_phash(image_path),
            "dhash": calculate_dhash(image_path),
        })

    return records


# =====================================================
# SECTION 06: PAIRWISE COMPARISON
# =====================================================

def compare_images(records):
    """
    Compare every unique image pair.

    Candidates are retained if either perceptual hash
    satisfies the selected screening threshold.
    """

    candidates = []

    total_pairs = len(records) * (len(records) - 1) // 2

    pairs = combinations(records, 2)

    for first, second in tqdm(
        pairs,
        total=total_pairs,
        desc="Comparing image pairs"
    ):

        phash_distance = hamming_distance(
            first["phash"],
            second["phash"]
        )

        dhash_distance = hamming_distance(
            first["dhash"],
            second["dhash"]
        )

        # Identify previously detected exact duplicates.
        exact_duplicate = (
            first["sha256"] == second["sha256"]
        )

        # Retain the smallest perceptual distance.
        minimum_distance = min(
            phash_distance,
            dhash_distance
        )

        # Ignore pairs outside the screening threshold.
        if (
            not exact_duplicate
            and minimum_distance > POSSIBLE_THRESHOLD
        ):
            continue

        # Assign a provisional candidate type.
        if exact_duplicate:
            similarity_type = "exact_duplicate"

        elif minimum_distance <= STRONG_THRESHOLD:
            similarity_type = "strong_candidate"

        else:
            similarity_type = "possible_candidate"

        # Record the pair for subsequent visual review.
        candidates.append({
            "image_1": first["filename"],
            "image_2": second["filename"],
            "path_1": first["relative_path"],
            "path_2": second["relative_path"],
            "class_1": first["class_name"],
            "class_2": second["class_name"],
            "phash_distance": phash_distance,
            "dhash_distance": dhash_distance,
            "minimum_distance": minimum_distance,
            "exact_duplicate": exact_duplicate,
            "same_class": (
                first["class_name"]
                == second["class_name"]
            ),
            "similarity_type": similarity_type,
            "review_status": "pending",
        })

    columns = [
        "image_1", "image_2",
        "path_1", "path_2",
        "class_1", "class_2",
        "phash_distance", "dhash_distance",
        "minimum_distance", "exact_duplicate",
        "same_class", "similarity_type",
        "review_status"
    ]

    return pd.DataFrame(
        candidates,
        columns=columns
    )


# =====================================================
# SECTION 07: MAIN EXECUTION
# =====================================================

def main():
    """
    Execute perceptual duplicate screening.
    """

    print("=" * 60)
    print("PERCEPTUAL NEAR-DUPLICATE DETECTION")
    print("=" * 60)

    # Load previously generated dataset inventory.
    inventory = pd.read_csv(
        INVENTORY_PATH,
        encoding="utf-8-sig"
    )

    # Select valid images only.
    inventory = inventory[
        inventory["status"] == "valid"
    ].copy()

    # Calculate image fingerprints.
    records = generate_hashes(inventory)

    # Compare all unique image pairs.
    candidates = compare_images(records)

    # Sort candidates by similarity.
    candidates = candidates.sort_values(
        [
            "exact_duplicate",
            "minimum_distance",
            "phash_distance",
            "dhash_distance",
            "image_1",
            "image_2"
        ],
        ascending=[
            False, True, True, True, True, True
        ]
    )

    # Save candidate pairs.
    candidates.to_csv(
        METRICS_DIR / "near_duplicate_candidates.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Generate quantitative screening summary.
    summary = {
        "total_images": len(records),
        "total_comparisons": (
            len(records) * (len(records) - 1) // 2
        ),
        "strong_threshold": STRONG_THRESHOLD,
        "possible_threshold": POSSIBLE_THRESHOLD,
        "total_candidate_pairs": len(candidates),
        "exact_duplicate_pairs": int(
            candidates["exact_duplicate"].sum()
        ),
        "strong_candidate_pairs": int(
            (
                candidates["similarity_type"]
                == "strong_candidate"
            ).sum()
        ),
        "possible_candidate_pairs": int(
            (
                candidates["similarity_type"]
                == "possible_candidate"
            ).sum()
        ),
        "cross_class_candidate_pairs": int(
            (
                candidates["same_class"] == False
            ).sum()
        ),
    }

    # Save summary as JSON.
    with open(
        METRICS_DIR / "near_duplicate_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    # Display screening results.
    print("\n========== SCREENING RESULTS ==========")

    print(json.dumps(summary, indent=4))

    print("\n========== TOP 20 CANDIDATES ==========")

    print(candidates[
        [
            "image_1",
            "image_2",
            "class_1",
            "class_2",
            "phash_distance",
            "dhash_distance",
            "similarity_type"
        ]
    ].head(20).to_string(index=False))

    print("\nNear-duplicate screening completed.")
    print("Visual verification is required.")


if __name__ == "__main__":
    main()
