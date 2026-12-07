
"""
Chinese Painting Aesthetic Classification

Phase: Independent Test Evaluation Visualization

Purpose:
    Generate publication-quality visualizations from the
    saved independent test evaluation results.

Figures:
    1. Model performance comparison.
    2. Logistic Regression confusion matrix.
    3. SVM-RBF confusion matrix.
    4. Random Forest confusion matrix.
    5. Per-class F1-score comparison.
    6. Prediction time comparison.

Important:
    This script only reads existing evaluation artifacts.
    It does not retrain models or modify predictions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# SECTION 01: PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "independent_test"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "independent_test"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_FILE = INPUT_DIR / "independent_test_summary.csv"

MODELS = [
    "LOGISTIC_REGRESSION",
    "SVM_RBF",
    "RANDOM_FOREST"
]

CLASSES = [
    "Desolate",
    "Elegant",
    "Majestic",
    "Tranquil",
    "Vibrant"
]

MODEL_LABELS = {
    "LOGISTIC_REGRESSION": "Logistic Regression",
    "SVM_RBF": "SVM-RBF",
    "RANDOM_FOREST": "Random Forest"
}

METRICS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted"
]


# ============================================================
# SECTION 02: LOAD AND VALIDATE RESULTS
# ============================================================

def load_summary():
    """Load and validate model comparison results."""

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(SUMMARY_FILE)

    data = pd.read_csv(SUMMARY_FILE)

    required = [
        "model",
        *METRICS,
        "prediction_time_seconds"
    ]

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing summary columns: {missing}"
        )

    if set(data["model"]) != set(MODELS):
        raise ValueError(
            "Unexpected model names in summary."
        )

    return data.set_index("model").loc[MODELS]


def load_classification_report(model):
    """Load per-class classification metrics."""

    path = (
        INPUT_DIR
        / f"{model}_classification_report.csv"
    )

    data = pd.read_csv(path)

    data = data.rename(
        columns={"Unnamed: 0": "class_name"}
    )

    required = [
        "class_name",
        "precision",
        "recall",
        "f1-score",
        "support"
    ]

    if not set(required).issubset(data.columns):
        raise ValueError(
            f"Invalid classification report: {path}"
        )

    data = data[
        data["class_name"].isin(CLASSES)
    ].copy()

    data["class_name"] = pd.Categorical(
        data["class_name"],
        categories=CLASSES,
        ordered=True
    )

    data = data.sort_values("class_name")

    if len(data) != len(CLASSES):
        raise ValueError(
            f"Missing class results for {model}"
        )

    return data


def load_confusion_matrix(model):
    """Load and validate a saved confusion matrix."""

    path = (
        INPUT_DIR
        / f"{model}_confusion_matrix.csv"
    )

    data = pd.read_csv(path)

    if "Actual" not in data.columns:
        raise ValueError(
            f"Missing Actual column: {path}"
        )

    data = data.set_index("Actual")

    data = data.reindex(
        index=CLASSES,
        columns=CLASSES
    )

    if data.isna().any().any():
        raise ValueError(
            f"Invalid confusion matrix: {model}"
        )

    return data.astype(int)


# ============================================================
# SECTION 03: MODEL PERFORMANCE COMPARISON
# ============================================================

def plot_model_comparison(summary):
    """Compare accuracy, precision, recall and F1."""

    metrics = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted"
    ]

    labels = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
        "Weighted F1"
    ]

    values = summary[metrics].values * 100

    fig, ax = plt.subplots(figsize=(12, 7))

    x = np.arange(len(MODELS))
    width = 0.15

    for i, label in enumerate(labels):

        ax.bar(
            x + (i - 2) * width,
            values[:, i],
            width,
            label=label
        )

    ax.set_title(
        "Independent Test: Model Performance Comparison",
        fontsize=15,
        fontweight="bold",
        pad=18
    )

    ax.set_ylabel("Performance (%)")

    ax.set_xlabel("Classification Models")

    ax.set_xticks(x)

    ax.set_xticklabels(
        [MODEL_LABELS[m] for m in MODELS]
    )

    ax.set_ylim(0, 100)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "model_performance_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# SECTION 04: CONFUSION MATRICES
# ============================================================

def plot_confusion_matrix(model):
    """Generate an individual confusion matrix."""

    matrix = load_confusion_matrix(model)

    fig, ax = plt.subplots(figsize=(8, 7))

    image = ax.imshow(
        matrix.values,
        interpolation="nearest",
        cmap="Blues"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Number of Images"
    )

    ax.set_title(
        f"{MODEL_LABELS[model]}: Confusion Matrix",
        fontsize=14,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("Predicted Class")

    ax.set_ylabel("Actual Class")

    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))

    ax.set_xticklabels(
        CLASSES,
        rotation=35,
        ha="right"
    )

    ax.set_yticklabels(CLASSES)

    threshold = matrix.values.max() / 2

    for row in range(len(CLASSES)):

        for col in range(len(CLASSES)):

            value = matrix.iloc[row, col]

            ax.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > threshold
                    else "black"
                ),
                fontsize=11
            )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{model.lower()}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# SECTION 05: PER-CLASS F1 COMPARISON
# ============================================================

def plot_per_class_f1():
    """Compare F1 scores across all five classes."""

    fig, ax = plt.subplots(figsize=(12, 7))

    x = np.arange(len(CLASSES))

    width = 0.24

    for i, model in enumerate(MODELS):

        report = load_classification_report(model)

        scores = report["f1-score"].values * 100

        ax.bar(
            x + (i - 1) * width,
            scores,
            width,
            label=MODEL_LABELS[model]
        )

    ax.set_title(
        "Independent Test: Per-Class F1-Score",
        fontsize=15,
        fontweight="bold",
        pad=18
    )

    ax.set_ylabel("F1-Score (%)")

    ax.set_xlabel("Aesthetic Categories")

    ax.set_xticks(x)

    ax.set_xticklabels(CLASSES)

    ax.set_ylim(0, 100)

    ax.legend()

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "per_class_f1_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# SECTION 06: PREDICTION TIME
# ============================================================

def plot_prediction_time(summary):
    """Compare prediction time across models."""

    times = (
        summary["prediction_time_seconds"]
        .values * 1000
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        [MODEL_LABELS[m] for m in MODELS],
        times
    )

    ax.set_title(
        "Independent Test: Model Prediction Time",
        fontsize=14,
        fontweight="bold",
        pad=15
    )

    ax.set_ylabel("Prediction Time (milliseconds)")

    ax.set_xlabel("Classification Models")

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    for bar, value in zip(bars, times):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f} ms",
            ha="center",
            va="bottom",
            fontsize=10
        )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "prediction_time_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# SECTION 07: MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)

    print(
        "INDEPENDENT TEST RESULTS VISUALIZATION"
    )

    print("=" * 70)

    summary = load_summary()

    print("\nModel summary validation: PASSED")

    for model in MODELS:

        load_classification_report(model)
        load_confusion_matrix(model)

        print(
            f"{MODEL_LABELS[model]}: "
            "Artifacts validated."
        )

    print("\nGenerating visualizations...")

    plot_model_comparison(summary)

    print("[1/6] Model comparison completed.")

    for model in MODELS:

        plot_confusion_matrix(model)

        print(
            f"Confusion matrix completed: "
            f"{MODEL_LABELS[model]}"
        )

    plot_per_class_f1()

    print("[5/6] Per-class F1 comparison completed.")

    plot_prediction_time(summary)

    print("[6/6] Prediction time comparison completed.")

    print("\n" + "=" * 70)

    print("VISUALIZATION COMPLETED SUCCESSFULLY")

    print("=" * 70)

    print("\nOutput directory:")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()
