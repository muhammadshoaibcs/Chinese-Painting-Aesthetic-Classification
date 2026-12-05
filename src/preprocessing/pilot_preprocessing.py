
"""
Chinese Painting Aesthetic Classification

Phase 03: Pilot Preprocessing Experiment

Purpose:
    1. Select five training paintings per category.
    2. Evaluate preprocessing correctness.
    3. Measure aspect ratio preservation.
    4. Calculate PSNR and SSIM.
    5. Measure computational efficiency.
    6. Generate comparative visualizations.
"""

# Import standard Python libraries.
from pathlib import Path
import time
import json
import hashlib

# Import scientific libraries.
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import image quality evaluation metrics.
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

# Import the validated preprocessing module.
from src.preprocessing.image_preprocessor import (
    ImagePreprocessor
)


# =====================================================
# SECTION 01: PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_MANIFEST = (
    PROJECT_ROOT
    / "datasets/processed/train_manifest.csv"
)

METRICS_DIR = (
    PROJECT_ROOT / "outputs/metrics"
)

FIGURES_DIR = (
    PROJECT_ROOT / "outputs/figures"
    / "preprocessing_pilot"
)

RANDOM_STATE = 42

SAMPLES_PER_CLASS = 5

EXPECTED_TRAIN_SHA256 = (
    "33ff463cdbf8259184ca1127376078469"
    "579f8c69b395abeb6d8b6f5dbbbb23c"
)

CLASS_ORDER = [
    "Majestic",
    "Tranquil",
    "Vibrant",
    "Elegant",
    "Desolate"
]


# =====================================================
# SECTION 02: REPRODUCIBLE SAMPLE SELECTION
# =====================================================

def select_pilot_samples():
    """Select five training images from each category."""

    # Verify the frozen training manifest.
    fingerprint = hashlib.sha256(
        TRAIN_MANIFEST.read_bytes()
    ).hexdigest()

    assert fingerprint == EXPECTED_TRAIN_SHA256

    # Load training images only.
    manifest = pd.read_csv(
        TRAIN_MANIFEST,
        encoding="utf-8-sig"
    )

    assert len(manifest) == 395

    assert (manifest["split"] == "train").all()

    selected_samples = []

    # Select an equal number from each category.
    for category in CLASS_ORDER:

        category_samples = manifest[
            manifest["class_name"] == category
        ]

        samples = category_samples.sample(
            n=SAMPLES_PER_CLASS,
            random_state=RANDOM_STATE
        )

        selected_samples.append(samples)

    # Combine all selected paintings.
    pilot = pd.concat(
        selected_samples,
        ignore_index=True
    )

    assert len(pilot) == 25

    assert pilot["sample_id"].is_unique

    return pilot


# =====================================================
# SECTION 03: IMAGE RECONSTRUCTION
# =====================================================

def reconstruct_image(result):
    """Reconstruct the painting at original resolution."""

    metadata = result["metadata"]

    # Extract the valid painting boundaries.
    top = metadata["padding_top"]
    left = metadata["padding_left"]

    height = metadata["resized_height"]
    width = metadata["resized_width"]

    # Remove artificial padding.
    valid_region = result["rgb"][
        top:top + height,
        left:left + width
    ]

    # Restore original dimensions.
    reconstructed = cv2.resize(
        valid_region,
        (
            metadata["original_width"],
            metadata["original_height"]
        ),
        interpolation=cv2.INTER_LINEAR
    )

    return reconstructed


# =====================================================
# SECTION 04: QUALITY METRICS
# =====================================================

def calculate_quality_metrics(original, result):
    """Calculate reconstruction and geometric metrics."""

    # Reconstruct the resized painting.
    reconstructed = reconstruct_image(result)

    # Convert to float before calculating pixel errors.
    difference = (
        original.astype(np.float64)
        - reconstructed.astype(np.float64)
    )

    # Calculate Mean Squared Error.
    mse = float(np.mean(difference ** 2))

    # Calculate PSNR.
    # Exact reconstruction produces infinite PSNR.
    psnr = (
        float(peak_signal_noise_ratio(
            original,
            reconstructed,
            data_range=255
        ))
        if mse > 0 else float("inf")
    )

    # Calculate RGB structural similarity.
    ssim = float(structural_similarity(
        original,
        reconstructed,
        channel_axis=2,
        data_range=255
    ))

    metadata = result["metadata"]

    # Calculate relative aspect ratio error.
    original_ratio = metadata[
        "original_aspect_ratio"
    ]

    resized_ratio = metadata[
        "resized_aspect_ratio"
    ]

    aspect_ratio_error = (
        abs(original_ratio - resized_ratio)
        / original_ratio * 100
    )

    return {
        "mse": mse,
        "psnr_db": psnr,
        "ssim": ssim,
        "aspect_ratio_error_pct": aspect_ratio_error
    }


# =====================================================
# SECTION 05: VISUAL COMPARISON
# =====================================================

def generate_comparison(
    sample,
    original,
    result,
    metrics
):
    """Generate an individual preprocessing comparison."""

    reconstructed = reconstruct_image(result)

    # Hide artificial padding in hue visualization.
    hue = np.ma.masked_where(
        result["mask"] == 0,
        result["hsv"][:, :, 0]
    )

    fig, axes = plt.subplots(
        2, 3,
        figsize=(13, 9)
    )

    axes[0, 0].imshow(original)
    axes[0, 0].set_title("Original Painting")

    axes[0, 1].imshow(result["rgb"])
    axes[0, 1].set_title("Standardized RGB")

    axes[0, 2].imshow(reconstructed)
    axes[0, 2].set_title("Reconstructed Painting")

    axes[1, 0].imshow(
        result["grayscale"],
        cmap="gray",
        vmin=0,
        vmax=255
    )
    axes[1, 0].set_title("Grayscale")

    axes[1, 1].imshow(
        hue,
        cmap="hsv",
        vmin=0,
        vmax=179
    )
    axes[1, 1].set_title("Hue - Masked")

    axes[1, 2].imshow(
        result["mask"],
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1, 2].set_title("Valid-Pixel Mask")

    # Hide unnecessary axes.
    for ax in axes.flat:
        ax.axis("off")

    # Add quantitative results to the figure.
    fig.suptitle(
        f"{sample['sample_id']} | "
        f"{sample['class_name']}\n"
        f"PSNR: {metrics['psnr_db']:.2f} dB | "
        f"SSIM: {metrics['ssim']:.4f}",
        fontsize=15
    )

    plt.tight_layout()

    output_path = FIGURES_DIR / (
        f"{sample['class_name']}_"
        f"{sample['sample_id']}.png"
    )

    plt.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()


# =====================================================
# SECTION 06: SUMMARY CHARTS
# =====================================================

def generate_summary_charts(results):
    """Generate category-wise quality assessment charts."""

    grouped = results.groupby(
        "class_name"
    ).mean(numeric_only=True).reindex(CLASS_ORDER)

    chart_settings = [
        ("psnr_db", "Mean PSNR", "PSNR (dB)"),
        ("ssim", "Mean SSIM", "SSIM"),
        (
            "valid_pixel_percentage",
            "Valid Painting Area",
            "Percentage (%)"
        ),
        (
            "aspect_ratio_error_pct",
            "Aspect Ratio Error",
            "Relative Error (%)"
        ),
        (
            "processing_time_ms",
            "Preprocessing Time",
            "Milliseconds"
        )
    ]

    for column, title, ylabel in chart_settings:

        values = grouped[column]

        # Avoid plotting infinite values.
        values = values.replace(
            [np.inf, -np.inf], np.nan
        )

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        bars = ax.bar(
            CLASS_ORDER,
            values,
            color="#4478AC"
        )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Aesthetic Category")

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.3
        )

        ax.margins(y=0.15)

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"{column}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    return grouped


# =====================================================
# SECTION 07: MAIN EXPERIMENT
# =====================================================

def main():
    """Execute the complete pilot experiment."""

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Initialize preprocessing.
    processor = ImagePreprocessor()

    # Select reproducible training samples.
    pilot = select_pilot_samples()

    records = []

    print("=" * 60)
    print("PILOT PREPROCESSING EXPERIMENT")
    print("=" * 60)

    print("\nSelected paintings:", len(pilot))

    print(pilot["class_name"].value_counts())

    # Process every selected painting.
    for index, sample in pilot.iterrows():

        image_path = (
            PROJECT_ROOT / sample["relative_path"]
        )

        # Verify the source image fingerprint.
        source_hash = hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()

        assert source_hash == sample["sha256"]

        # Load original painting for quality assessment.
        original = processor.load_image(image_path)

        # Measure complete preprocessing runtime.
        start_time = time.perf_counter()

        result = processor.preprocess_image(
            image_path
        )

        processing_time = (
            time.perf_counter() - start_time
        ) * 1000

        # Calculate quantitative quality metrics.
        metrics = calculate_quality_metrics(
            original,
            result
        )

        # Combine experiment results.
        record = {
            "sample_id": sample["sample_id"],
            "filename": sample["filename"],
            "class_name": sample["class_name"],
            **result["metadata"],
            **metrics,
            "processing_time_ms": processing_time,
            "status": "passed"
        }

        records.append(record)

        # Generate visual comparison.
        generate_comparison(
            sample,
            original,
            result,
            metrics
        )

        print(
            f"[{index + 1:02d}/25] "
            f"{sample['sample_id']} | "
            f"{sample['class_name']} | "
            f"PSNR={metrics['psnr_db']:.2f} dB | "
            f"SSIM={metrics['ssim']:.4f} | "
            f"Time={processing_time:.2f} ms"
        )

    # Convert records into a structured table.
    results = pd.DataFrame(records)

    # Save image-level metrics.
    results.to_csv(
        METRICS_DIR / "preprocessing_pilot_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Generate category-level statistics.
    grouped = generate_summary_charts(results)

    grouped.to_csv(
        METRICS_DIR / "preprocessing_pilot_by_class.csv"
    )

    # Separate finite PSNR values for summary statistics.
    finite_psnr = results.loc[
        np.isfinite(results["psnr_db"]),
        "psnr_db"
    ]

    # Prepare experiment summary.
    summary = {
        "experiment": "preprocessing_pilot",
        "dataset": "CUC-2019",
        "subset": "training_only",
        "random_state": RANDOM_STATE,
        "samples_per_class": SAMPLES_PER_CLASS,
        "total_samples": len(results),
        "successful_samples": int(
            (results["status"] == "passed").sum()
        ),
        "failed_samples": int(
            (results["status"] != "passed").sum()
        ),
        "mean_psnr_db": (
            float(finite_psnr.mean())
            if len(finite_psnr) else None
        ),
        "infinite_psnr_samples": int(
            np.isinf(results["psnr_db"]).sum()
        ),
        "mean_ssim": float(
            results["ssim"].mean()
        ),
        "minimum_ssim": float(
            results["ssim"].min()
        ),
        "mean_aspect_ratio_error_pct": float(
            results["aspect_ratio_error_pct"].mean()
        ),
        "maximum_aspect_ratio_error_pct": float(
            results["aspect_ratio_error_pct"].max()
        ),
        "mean_valid_pixel_percentage": float(
            results["valid_pixel_percentage"].mean()
        ),
        "mean_padding_percentage": float(
            results["padding_percentage"].mean()
        ),
        "mean_processing_time_ms": float(
            results["processing_time_ms"].mean()
        )
    }

    # Save summary as standard JSON.
    with open(
        METRICS_DIR / "preprocessing_pilot_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n========== CATEGORY RESULTS ==========")

    print(grouped[[
        "psnr_db",
        "ssim",
        "aspect_ratio_error_pct",
        "valid_pixel_percentage",
        "processing_time_ms"
    ]].round(4).to_string())

    print("\n========== PILOT SUMMARY ==========")

    print(json.dumps(summary, indent=4))

    print("\nPilot preprocessing completed successfully.")


if __name__ == "__main__":
    main()
