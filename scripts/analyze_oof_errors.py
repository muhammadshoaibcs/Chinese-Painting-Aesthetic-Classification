
"""
Chinese Painting Aesthetic Classification

OOF Error Analysis
------------------
Analyze class-level and fold-level classification errors
for the three leading experimental configurations.

No model training is performed.
No independent test data is accessed.
"""

from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    ROOT
    / "outputs/metrics/original_cuc_comparison/details"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/metrics/original_cuc_comparison/error_analysis"
)

CLASS_NAMES = [
    "Desolate",
    "Elegant",
    "Majestic",
    "Tranquil",
    "Vibrant",
]

EXPERIMENTS = [
    ("EXP_E_NDD_PCA_3", "M05_SVM_RBF"),
    ("EXP_D_NDD_PCA_1", "M05_SVM_RBF"),
    ("EXP_E_NDD_PCA_3", "M06_RANDOM_FOREST"),
]


def load_predictions(experiment, model):
    """Load and validate frozen OOF predictions."""

    stem = f"{experiment}__{model}"

    path = INPUT_DIR / f"{stem}_oof_predictions.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = {
        "sample_id",
        "class_name",
        "predicted_class",
        "validation_fold",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{stem}: Missing columns: {sorted(missing)}"
        )

    if df["sample_id"].duplicated().any():
        raise ValueError(
            f"{stem}: Duplicate sample IDs detected."
        )

    if len(df) != 395:
        raise ValueError(
            f"{stem}: Expected 395 OOF samples, "
            f"found {len(df)}."
        )

    if not set(df["class_name"]).issubset(CLASS_NAMES):
        raise ValueError("Unexpected ground-truth class.")

    if not set(df["predicted_class"]).issubset(CLASS_NAMES):
        raise ValueError("Unexpected predicted class.")

    return stem, df


def calculate_class_metrics(y_true, y_pred):
    """Calculate precision, recall, F1 and support."""

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=CLASS_NAMES,
            zero_division=0,
        )
    )

    return precision, recall, f1, support


def analyze_experiment(stem, df):

    fold_results = []
    class_results = []
    confusion_pairs = []
    pooled_results = []

    print("\n" + "=" * 75)
    print(stem)
    print("=" * 75)

    # -------------------------------------------------
    # 1. Pooled OOF evaluation
    # -------------------------------------------------

    y_true = df["class_name"]
    y_pred = df["predicted_class"]

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = (
        calculate_class_metrics(y_true, y_pred)
    )

    print("\nPOOLED OOF RESULTS")
    print("Accuracy:", round(accuracy, 4))
    print("Macro-F1:", round(f1.mean(), 4))

    for index, class_name in enumerate(CLASS_NAMES):

        result = {
            "experiment": stem,
            "class_name": class_name,
            "precision": precision[index],
            "recall": recall[index],
            "f1_score": f1[index],
            "support": support[index],
        }

        pooled_results.append(result)

        print(
            f"{class_name:12s} "
            f"Precision={precision[index]:.4f} "
            f"Recall={recall[index]:.4f} "
            f"F1={f1[index]:.4f}"
        )

    # -------------------------------------------------
    # 2. Pooled confusion matrix
    # -------------------------------------------------

    matrix = pd.crosstab(
        y_true,
        y_pred,
    ).reindex(
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
        fill_value=0,
    )

    print("\nPOOLED CONFUSION MATRIX")
    print(matrix.to_string())

    matrix.to_csv(
        OUTPUT_DIR / f"{stem}_pooled_confusion.csv"
    )

    # -------------------------------------------------
    # 3. Fold-specific analysis
    # -------------------------------------------------

    for fold, fold_df in df.groupby(
        "validation_fold",
        sort=True,
    ):

        true = fold_df["class_name"]
        predicted = fold_df["predicted_class"]

        fold_accuracy = accuracy_score(true, predicted)

        p, r, scores, _ = (
            calculate_class_metrics(true, predicted)
        )

        _, _, macro_f1, _ = (
            precision_recall_fscore_support(
                true,
                predicted,
                average="macro",
                zero_division=0,
            )
        )

        fold_results.append({
            "experiment": stem,
            "fold": fold,
            "samples": len(fold_df),
            "accuracy": fold_accuracy,
            "macro_precision": macro_f1 if False else p.mean(),
            "macro_recall": r.mean(),
            "macro_f1": macro_f1,
        })

        print(
            f"\nFold {fold}: "
            f"Accuracy={fold_accuracy:.4f}, "
            f"Macro-F1={macro_f1:.4f}"
        )

        for index, class_name in enumerate(CLASS_NAMES):

            class_results.append({
                "experiment": stem,
                "fold": fold,
                "class_name": class_name,
                "precision": p[index],
                "recall": r[index],
                "f1_score": scores[index],
            })

        fold_matrix = pd.crosstab(
            true,
            predicted,
        ).reindex(
            index=CLASS_NAMES,
            columns=CLASS_NAMES,
            fill_value=0,
        )

        # Extract incorrect class pairs.
        for actual in CLASS_NAMES:

            actual_support = int(
                fold_matrix.loc[actual].sum()
            )

            for predicted_class in CLASS_NAMES:

                if actual == predicted_class:
                    continue

                count = int(
                    fold_matrix.loc[
                        actual,
                        predicted_class
                    ]
                )

                if count > 0:

                    confusion_pairs.append({
                        "experiment": stem,
                        "fold": fold,
                        "actual_class": actual,
                        "predicted_class": predicted_class,
                        "errors": count,
                        "actual_support": actual_support,
                        "class_error_rate": (
                            count / actual_support
                            if actual_support else 0
                        ),
                    })

    return (
        fold_results,
        class_results,
        confusion_pairs,
        pooled_results,
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_folds = []
    all_classes = []
    all_pairs = []
    all_pooled = []

    print("\n========== OOF ERROR ANALYSIS ==========")

    for experiment, model in EXPERIMENTS:

        stem, df = load_predictions(
            experiment,
            model,
        )

        results = analyze_experiment(stem, df)

        all_folds.extend(results[0])
        all_classes.extend(results[1])
        all_pairs.extend(results[2])
        all_pooled.extend(results[3])

    # -------------------------------------------------
    # 4. Save all evaluation tables
    # -------------------------------------------------

    pd.DataFrame(all_folds).to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False,
    )

    pd.DataFrame(all_classes).to_csv(
        OUTPUT_DIR / "fold_class_metrics.csv",
        index=False,
    )

    pd.DataFrame(all_pairs).to_csv(
        OUTPUT_DIR / "confusion_pairs_by_fold.csv",
        index=False,
    )

    pd.DataFrame(all_pooled).to_csv(
        OUTPUT_DIR / "pooled_class_metrics.csv",
        index=False,
    )

    print("\n========== ANALYSIS COMPLETED ==========")

    print("Configurations:", len(EXPERIMENTS))
    print("Fold records:", len(all_folds))
    print("Class-level fold records:", len(all_classes))

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nGenerated files:")

    for path in sorted(OUTPUT_DIR.glob("*.csv")):
        print("-", path.name)


if __name__ == "__main__":
    main()
