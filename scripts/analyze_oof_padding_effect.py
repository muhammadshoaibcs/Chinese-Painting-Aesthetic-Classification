
"""
Chinese Painting Aesthetic Classification

EXP-L1: Padding and OOF Error Analysis

Compare image geometry and padding between
correctly and incorrectly classified samples.

Uses training partition only.
No model training or test-set access.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

PREDICTION_PATH = (
    ROOT
    / "outputs/metrics/original_cuc_comparison/details/"
    "EXP_E_NDD_PCA_3__M05_SVM_RBF_oof_predictions.csv"
)

METADATA_PATH = (
    ROOT
    / "datasets/processed/metadata/"
    "train_preprocessing_metadata.csv"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/metrics/original_cuc_comparison/"
    "error_analysis/padding_analysis"
)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions = pd.read_csv(
        PREDICTION_PATH,
        dtype={"sample_id": str},
    )

    metadata = pd.read_csv(
        METADATA_PATH,
        dtype={"sample_id": str},
    )

    # Merge OOF predictions with preprocessing metadata.
    df = predictions.merge(
        metadata,
        on="sample_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_metadata"),
    )

    if len(df) != 395:
        raise ValueError(
            "Expected 395 training OOF samples."
        )

    if df["padding_percentage"].isna().any():
        raise ValueError("Missing padding metadata.")

    # Identify correct and incorrect predictions.
    df["prediction_status"] = (
        df["class_name"] == df["predicted_class"]
    ).map({
        True: "Correct",
        False: "Misclassified",
    })

    # -------------------------------------------------
    # 1. Overall padding comparison
    # -------------------------------------------------

    overall = df.groupby(
        "prediction_status"
    ).agg(
        samples=("sample_id", "count"),
        mean_padding=("padding_percentage", "mean"),
        median_padding=("padding_percentage", "median"),
        mean_valid_pixels=("valid_pixel_percentage", "mean"),
        mean_aspect_ratio=("original_aspect_ratio", "mean"),
    ).round(4)

    print("\n========== OVERALL PADDING ANALYSIS ==========")
    print(overall.to_string())

    overall.to_csv(
        OUTPUT_DIR / "overall_padding_comparison.csv"
    )

    # -------------------------------------------------
    # 2. Class-specific padding comparison
    # -------------------------------------------------

    class_summary = df.groupby(
        ["class_name", "prediction_status"]
    ).agg(
        samples=("sample_id", "count"),
        mean_padding=("padding_percentage", "mean"),
        median_padding=("padding_percentage", "median"),
        mean_valid_pixels=("valid_pixel_percentage", "mean"),
        mean_aspect_ratio=("original_aspect_ratio", "mean"),
    ).round(4).reset_index()

    print("\n========== CLASS-SPECIFIC PADDING ==========")
    print(class_summary.to_string(index=False))

    class_summary.to_csv(
        OUTPUT_DIR / "class_padding_comparison.csv",
        index=False,
    )

    # -------------------------------------------------
    # 3. Confusion-pair padding analysis
    # -------------------------------------------------

    errors = df[
        df["prediction_status"] == "Misclassified"
    ].copy()

    errors["confusion_pair"] = (
        errors["class_name"]
        + " -> "
        + errors["predicted_class"]
    )

    pair_summary = errors.groupby(
        "confusion_pair"
    ).agg(
        samples=("sample_id", "count"),
        mean_padding=("padding_percentage", "mean"),
        median_padding=("padding_percentage", "median"),
        mean_valid_pixels=("valid_pixel_percentage", "mean"),
        mean_aspect_ratio=("original_aspect_ratio", "mean"),
    ).round(4).reset_index()

    pair_summary = pair_summary.sort_values(
        "samples",
        ascending=False,
    )

    print("\n========== CONFUSION-PAIR PADDING ==========")
    print(pair_summary.to_string(index=False))

    pair_summary.to_csv(
        OUTPUT_DIR / "confusion_pair_padding.csv",
        index=False,
    )

    # -------------------------------------------------
    # 4. Save complete sample-level analysis
    # -------------------------------------------------

    df.to_csv(
        OUTPUT_DIR / "oof_padding_sample_analysis.csv",
        index=False,
    )

    print("\n========== EXP-L1 COMPLETED ==========")

    print("Total samples:", len(df))
    print("Correct:", (df["prediction_status"] == "Correct").sum())
    print("Misclassified:", len(errors))

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
