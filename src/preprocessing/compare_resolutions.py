
"""
Chinese Painting Aesthetic Classification

Phase 03: Resolution Sensitivity Experiment

Purpose:
    Compare 256, 384 and 512 pixel resolutions
    using the same 25 training paintings.

Evaluation:
    PSNR, SSIM, MSE, aspect ratio error,
    processing time and output memory.
"""

# Import standard Python libraries.
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import time
import json

# Import scientific libraries.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml

# Import the validated preprocessing module.
from src.preprocessing.image_preprocessor import (
    ImagePreprocessor
)

# Reuse existing pilot experiment functions.
from src.preprocessing.pilot_preprocessing import (
    select_pilot_samples,
    calculate_quality_metrics,
    reconstruct_image
)


# =====================================================
# SECTION 01: EXPERIMENT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = PROJECT_ROOT / "configs/config.yaml"

METRICS_DIR = PROJECT_ROOT / "outputs/metrics"

FIGURES_DIR = (
    PROJECT_ROOT
    / "outputs/figures/resolution_comparison"
)

RESOLUTIONS = [256, 384, 512]

CRITICAL_SAMPLES = [
    "CUC-0070",
    "CUC-0016",
    "CUC-0387",
    "CUC-0125",
    "CUC-0461"
]

CLASS_ORDER = [
    "Majestic",
    "Tranquil",
    "Vibrant",
    "Elegant",
    "Desolate"
]


# =====================================================
# SECTION 02: CREATE EXPERIMENT CONFIGURATIONS
# =====================================================

def create_processor(resolution, temporary_dir):
    """
    Create a preprocessing instance for one resolution.

    Temporary configurations prevent modification of
    the original project configuration.
    """

    # Load the existing configuration.
    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    # Change only the target dimensions.
    config["preprocessing"]["target_width"] = resolution

    config["preprocessing"]["target_height"] = resolution

    # Create a temporary YAML configuration.
    temporary_path = (
        Path(temporary_dir)
        / f"config_{resolution}.yaml"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        yaml.safe_dump(config, file)

    return ImagePreprocessor(temporary_path)


# =====================================================
# SECTION 03: MEASURE PROCESSING TIME
# =====================================================

def timed_preprocessing(processor, image_path):
    """
    Execute preprocessing three times.

    Use the median runtime to reduce the influence
    of occasional system activity.
    """

    durations = []

    # Warm up image processing and file access.
    processor.preprocess_image(image_path)

    for _ in range(3):

        start = time.perf_counter()

        result = processor.preprocess_image(
            image_path
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        durations.append(elapsed)

    return result, float(np.median(durations))


# =====================================================
# SECTION 04: GENERATE CRITICAL SAMPLE COMPARISONS
# =====================================================

def generate_sample_comparison(
    sample,
    original,
    results
):
    """Compare reconstruction quality at all resolutions."""

    fig, axes = plt.subplots(
        1, 4,
        figsize=(17, 6)
    )

    # Display the original painting.
    axes[0].imshow(original)

    axes[0].set_title("Original")

    # Display each reconstructed painting.
    for index, resolution in enumerate(
        RESOLUTIONS,
        start=1
    ):

        result, metrics = results[resolution]

        reconstructed = reconstruct_image(result)

        axes[index].imshow(reconstructed)

        axes[index].set_title(
            f"{resolution} x {resolution}\n"
            f"PSNR: {metrics['psnr_db']:.2f} dB\n"
            f"SSIM: {metrics['ssim']:.4f}"
        )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"{sample['sample_id']} | "
        f"{sample['class_name']}",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / f"{sample['sample_id']}_comparison.png",
        dpi=220,
        bbox_inches="tight"
    )

    plt.close()


# =====================================================
# SECTION 05: GENERATE SUMMARY CHARTS
# =====================================================

def generate_charts(summary, results):
    """Visualize quality and computational trade-offs."""

    chart_settings = [
        ("mean_psnr_db", "Mean PSNR", "PSNR (dB)"),
        ("mean_ssim", "Mean SSIM", "SSIM"),
        (
            "mean_processing_time_ms",
            "Processing Time",
            "Milliseconds"
        ),
        (
            "mean_output_memory_mb",
            "Output Memory",
            "Memory (MiB)"
        ),
        (
            "mean_aspect_ratio_error_pct",
            "Aspect Ratio Error",
            "Relative Error (%)"
        )
    ]

    for column, title, ylabel in chart_settings:

        fig, ax = plt.subplots(figsize=(8, 5))

        bars = ax.bar(
            summary["resolution"].astype(str),
            summary[column],
            color="#4478AC"
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=4
        )

        ax.set_title(title)

        ax.set_xlabel("Target Resolution")

        ax.set_ylabel(ylabel)

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.3
        )

        if column == "mean_ssim":
            ax.set_ylim(0, 1.08)
        else:
            ax.margins(y=0.15)

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"{column}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    # Compare structural similarity across categories.
    class_ssim = results.pivot_table(
        index="class_name",
        columns="resolution",
        values="ssim",
        aggfunc="mean"
    ).reindex(CLASS_ORDER)

    ax = class_ssim.plot(
        kind="bar",
        figsize=(11, 6),
        color=[
            "#4478AC",
            "#78A68A",
            "#D6A354"
        ]
    )

    ax.set_title(
        "Resolution Sensitivity by Aesthetic Category"
    )

    ax.set_ylabel("Mean SSIM")

    ax.set_xlabel("Aesthetic Category")

    ax.set_ylim(0, 1.08)

    ax.legend(title="Resolution")

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "category_ssim_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =====================================================
# SECTION 06: MAIN EXPERIMENT
# =====================================================

def main():
    """Execute the controlled resolution experiment."""

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Record the original configuration fingerprint.
    original_config_hash = hashlib.sha256(
        CONFIG_PATH.read_bytes()
    ).hexdigest()

    # Select exactly the same training paintings.
    pilot = select_pilot_samples()

    # Verify that the previous pilot used these samples.
    previous = pd.read_csv(
        METRICS_DIR
        / "preprocessing_pilot_results.csv",
        encoding="utf-8-sig"
    )

    assert set(pilot["sample_id"]) == set(
        previous["sample_id"]
    )

    assert len(pilot) == 25

    records = []

    print("=" * 60)
    print("RESOLUTION SENSITIVITY EXPERIMENT")
    print("=" * 60)

    # Temporary configurations are automatically removed.
    with TemporaryDirectory() as temporary_dir:

        processors = {
            resolution: create_processor(
                resolution,
                temporary_dir
            )
            for resolution in RESOLUTIONS
        }

        # Process every painting at all resolutions.
        for index, sample in pilot.iterrows():

            image_path = (
                PROJECT_ROOT / sample["relative_path"]
            )

            # Verify source image integrity.
            source_hash = hashlib.sha256(
                image_path.read_bytes()
            ).hexdigest()

            assert source_hash == sample["sha256"]

            original = processors[256].load_image(
                image_path
            )

            sample_results = {}

            for resolution in RESOLUTIONS:

                processor = processors[resolution]

                result, elapsed = timed_preprocessing(
                    processor,
                    image_path
                )

                metrics = calculate_quality_metrics(
                    original,
                    result
                )

                # Calculate returned array memory.
                memory_bytes = sum(
                    result[key].nbytes
                    for key in [
                        "rgb",
                        "hsv",
                        "grayscale",
                        "mask"
                    ]
                )

                record = {
                    "sample_id": sample["sample_id"],
                    "class_name": sample["class_name"],
                    "resolution": resolution,
                    **metrics,
                    **result["metadata"],
                    "processing_time_ms": elapsed,
                    "output_memory_mb": (
                        memory_bytes / (1024 ** 2)
                    )
                }

                records.append(record)

                sample_results[resolution] = (
                    result,
                    metrics
                )

                print(
                    f"[{index + 1:02d}/25] "
                    f"{sample['sample_id']} | "
                    f"{resolution}px | "
                    f"PSNR={metrics['psnr_db']:.2f} | "
                    f"SSIM={metrics['ssim']:.4f} | "
                    f"Time={elapsed:.2f} ms"
                )

            # Generate comparisons for low-SSIM paintings.
            if sample["sample_id"] in CRITICAL_SAMPLES:

                generate_sample_comparison(
                    sample,
                    original,
                    sample_results
                )

    # Verify that the original configuration is unchanged.
    assert hashlib.sha256(
        CONFIG_PATH.read_bytes()
    ).hexdigest() == original_config_hash

    results = pd.DataFrame(records)

    # Verify experiment coverage.
    assert len(results) == 75

    assert not results.duplicated(
        ["sample_id", "resolution"]
    ).any()

    assert (
        results.groupby("resolution").size() == 25
    ).all()

    # Save all individual results.
    results.to_csv(
        METRICS_DIR / "resolution_comparison_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Calculate means using finite PSNR values.
    results["finite_psnr"] = results["psnr_db"].where(
        np.isfinite(results["psnr_db"])
    )

    summary = results.groupby(
        "resolution"
    ).agg(
        samples=("sample_id", "count"),
        mean_psnr_db=("finite_psnr", "mean"),
        infinite_psnr_samples=(
            "psnr_db",
            lambda x: int(np.isinf(x).sum())
        ),
        mean_ssim=("ssim", "mean"),
        minimum_ssim=("ssim", "min"),
        mean_mse=("mse", "mean"),
        mean_aspect_ratio_error_pct=(
            "aspect_ratio_error_pct", "mean"
        ),
        mean_processing_time_ms=(
            "processing_time_ms", "mean"
        ),
        mean_output_memory_mb=(
            "output_memory_mb", "mean"
        )
    ).reset_index()

    # Save resolution-level results.
    summary.to_csv(
        METRICS_DIR / "resolution_comparison_summary.csv",
        index=False
    )

    # Calculate paired improvements over 256 pixels.
    paired = results.pivot(
        index="sample_id",
        columns="resolution",
        values="ssim"
    )

    paired["gain_384_vs_256"] = (
        paired[384] - paired[256]
    )

    paired["gain_512_vs_256"] = (
        paired[512] - paired[256]
    )

    paired.to_csv(
        METRICS_DIR / "resolution_paired_ssim.csv"
    )

    # Save category-level results.
    category_results = results.groupby(
        ["resolution", "class_name"]
    ).agg(
        mean_psnr_db=("finite_psnr", "mean"),
        mean_ssim=("ssim", "mean"),
        mean_processing_time_ms=(
            "processing_time_ms", "mean"
        )
    )

    category_results.to_csv(
        METRICS_DIR / "resolution_comparison_by_class.csv"
    )

    # Generate visualizations.
    generate_charts(summary, results)

    # Save reproducibility information.
    experiment_summary = {
        "experiment": "resolution_sensitivity",
        "subset": "training_only",
        "resolutions": RESOLUTIONS,
        "unique_paintings": 25,
        "total_evaluations": len(results),
        "configuration_unchanged": True,
        "original_config_sha256": original_config_hash,
        "mean_ssim_gain_384_vs_256": float(
            paired["gain_384_vs_256"].mean()
        ),
        "mean_ssim_gain_512_vs_256": float(
            paired["gain_512_vs_256"].mean()
        ),
        "improved_samples_384": int(
            (paired["gain_384_vs_256"] > 0).sum()
        ),
        "improved_samples_512": int(
            (paired["gain_512_vs_256"] > 0).sum()
        )
    }

    with open(
        METRICS_DIR / "resolution_experiment.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            experiment_summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n========== RESOLUTION SUMMARY ==========")

    print(summary.round(4).to_string(index=False))

    print("\n========== CATEGORY RESULTS ==========")

    print(category_results.round(4).to_string())

    print("\n========== PAIRED SSIM IMPROVEMENT ==========")

    print(json.dumps(experiment_summary, indent=4))

    print("\nResolution sensitivity experiment: PASSED")


if __name__ == "__main__":
    main()
