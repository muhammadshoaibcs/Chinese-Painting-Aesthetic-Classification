
"""
EXP-L1B: Statistical Validation of Padding Effects

Compare correct and misclassified OOF samples using:
    - Mann-Whitney U test
    - Rank-biserial correlation
    - Holm multiple-testing correction

Training partition only.
No model training.
No independent test access.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT
    / "outputs/metrics/original_cuc_comparison/"
    "error_analysis/padding_analysis/"
    "oof_padding_sample_analysis.csv"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/metrics/original_cuc_comparison/"
    "error_analysis/padding_analysis"
)

CLASSES = [
    "Desolate",
    "Elegant",
    "Majestic",
    "Tranquil",
    "Vibrant",
]

METRICS = [
    "padding_percentage",
    "original_aspect_ratio",
]


def holm_correction(p_values):
    """Apply Holm-Bonferroni correction."""

    p_values = np.asarray(p_values, dtype=float)

    count = len(p_values)

    order = np.argsort(p_values)

    adjusted = np.empty(count)

    running_max = 0.0

    for rank, index in enumerate(order):

        value = (count - rank) * p_values[index]

        running_max = max(running_max, value)

        adjusted[index] = min(running_max, 1.0)

    return adjusted


def compare_groups(correct, incorrect, metric, category):

    correct = correct[metric].dropna().to_numpy()
    incorrect = incorrect[metric].dropna().to_numpy()

    if len(correct) < 2 or len(incorrect) < 2:
        return None

    test = mannwhitneyu(
        correct,
        incorrect,
        alternative="two-sided",
        method="auto",
    )

    denominator = len(correct) * len(incorrect)

    rank_biserial = (
        2 * test.statistic / denominator
    ) - 1

    return {
        "category": category,
        "metric": metric,
        "correct_samples": len(correct),
        "incorrect_samples": len(incorrect),
        "correct_mean": correct.mean(),
        "incorrect_mean": incorrect.mean(),
        "correct_median": np.median(correct),
        "incorrect_median": np.median(incorrect),
        "mean_difference": (
            incorrect.mean() - correct.mean()
        ),
        "mann_whitney_u": test.statistic,
        "p_value": test.pvalue,
        "rank_biserial": rank_biserial,
    }


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        INPUT_PATH,
        dtype={"sample_id": str},
    )

    results = []

    # Overall comparison.
    for metric in METRICS:

        correct = df[
            df["prediction_status"] == "Correct"
        ]

        incorrect = df[
            df["prediction_status"] == "Misclassified"
        ]

        result = compare_groups(
            correct,
            incorrect,
            metric,
            "OVERALL",
        )

        if result:
            results.append(result)

    # Class-specific comparison.
    for class_name in CLASSES:

        subset = df[
            df["class_name"] == class_name
        ]

        correct = subset[
            subset["prediction_status"] == "Correct"
        ]

        incorrect = subset[
            subset["prediction_status"] == "Misclassified"
        ]

        for metric in METRICS:

            result = compare_groups(
                correct,
                incorrect,
                metric,
                class_name,
            )

            if result:
                results.append(result)

    results = pd.DataFrame(results)

    results["p_value_holm"] = holm_correction(
        results["p_value"].to_numpy()
    )

    results["significant_holm_0_05"] = (
        results["p_value_holm"] < 0.05
    )

    results.to_csv(
        OUTPUT_DIR / "padding_statistical_tests.csv",
        index=False,
    )

    print("\n========== EXP-L1B STATISTICAL RESULTS ==========")

    columns = [
        "category",
        "metric",
        "correct_samples",
        "incorrect_samples",
        "mean_difference",
        "p_value",
        "p_value_holm",
        "rank_biserial",
        "significant_holm_0_05",
    ]

    print(
        results[columns].round(5).to_string(index=False)
    )

    print("\n========== COMPLETED ==========")

    print("Tests performed:", len(results))

    print(
        "Holm-significant tests:",
        int(results["significant_holm_0_05"].sum()),
    )

    print(
        "\nSaved:",
        OUTPUT_DIR / "padding_statistical_tests.csv",
    )


if __name__ == "__main__":
    main()
