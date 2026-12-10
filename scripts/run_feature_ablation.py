
"""
EXP-L2: Feature-Family Ablation Study

Chinese Painting Aesthetic Classification

Purpose:
    Evaluate the contribution of individual feature families
    and their combinations.

Protocol:
    - 395 frozen training samples.
    - 15 feature combinations.
    - 3 fixed classifiers.
    - Existing five-fold validation assignments.
    - 225 total model fits.
    - No independent test data.
    - No PCA refitting.
    - No feature extraction.

Outputs:
    - Classification metrics.
    - Fold-level performance.
    - Per-class performance.
    - Out-of-fold predictions.
    - Confusion matrices.
    - Comparison graphs.
"""

from pathlib import Path
from itertools import combinations
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RANDOM_SEED = 42
N_SPLITS = 5

EXPECTED_SAMPLES = 395
EXPECTED_CLASSES = [
    "Desolate",
    "Elegant",
    "Majestic",
    "Tranquil",
    "Vibrant",
]

FAMILY_FILES = {
    "F01_COLOR": (
        "outputs/features/color/"
        "train_color_features.csv"
    ),

    "F02_TEXTURE": (
        "outputs/features/texture/"
        "train_texture_features.csv"
    ),

    "F04_COMPOSITION": (
        "outputs/features/composition/"
        "train_composition_features.csv"
    ),

    "F06_STRUCTURAL": (
        "outputs/features/structural_reduced/"
        "train_structural_reduced_features.csv"
    ),
}

EXPECTED_DIMENSIONS = {
    "F01_COLOR": 91,
    "F02_TEXTURE": 70,
    "F04_COMPOSITION": 160,
    "F06_STRUCTURAL": 114,
}

FUSED_PATH = (
    ROOT
    / "outputs/features/fused/train_fused_features.csv"
)

FOLD_PATH = (
    ROOT
    / "outputs/metrics/original_cuc_comparison/"
    "cv_fold_assignments.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs/metrics/feature_ablation"
)

PREDICTION_DIR = OUTPUT_DIR / "oof_predictions"
FIGURE_DIR = OUTPUT_DIR / "figures"

for directory in [
    OUTPUT_DIR,
    PREDICTION_DIR,
    FIGURE_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# Metadata and processing fields are never model features.
NON_FEATURE_COLUMNS = {
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
    "extraction_time_ms",
}

METADATA_COLUMNS = [
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
]

METRIC_NAMES = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
]


# ============================================================
# 2. LOAD AND VALIDATE FOLD ASSIGNMENTS
# ============================================================

def load_fold_assignments():
    """Load the original frozen five-fold assignments."""

    if not FOLD_PATH.exists():
        raise FileNotFoundError(FOLD_PATH)

    folds = pd.read_csv(
        FOLD_PATH,
        dtype={"sample_id": str},
    )

    required = METADATA_COLUMNS + ["validation_fold"]

    missing = set(required) - set(folds.columns)

    if missing:
        raise ValueError(
            f"Missing fold columns: {missing}"
        )

    if len(folds) != EXPECTED_SAMPLES:
        raise ValueError("Unexpected fold sample count.")

    if not folds["sample_id"].is_unique:
        raise ValueError("Duplicate fold sample IDs.")

    if set(folds["class_name"]) != set(EXPECTED_CLASSES):
        raise ValueError("Unexpected class labels in folds.")

    if set(folds["split"]) != {"train"}:
        raise ValueError("Fold file contains non-training samples.")

    folds["validation_fold"] = pd.to_numeric(
        folds["validation_fold"],
        errors="raise",
    ).astype(int)

    if set(folds["validation_fold"]) != set(
        range(1, N_SPLITS + 1)
    ):
        raise ValueError("Unexpected validation fold numbers.")

    print("\n========== FOLD VALIDATION ==========")

    for fold in range(1, N_SPLITS + 1):

        subset = folds[
            folds["validation_fold"] == fold
        ]

        if set(subset["class_name"]) != set(EXPECTED_CLASSES):
            raise ValueError(
                f"Fold {fold} does not contain all classes."
            )

        print(
            f"Fold {fold}: {len(subset)} validation samples"
        )

    print("Original fold assignments: PASSED")

    return folds.reset_index(drop=True)


# ============================================================
# 3. LOAD INDIVIDUAL FEATURE FAMILIES
# ============================================================

def load_feature_families(folds):
    """Load and validate all four frozen feature datasets."""

    family_data = {}
    family_columns = {}

    canonical_ids = folds["sample_id"].tolist()

    print("\n========== FEATURE FAMILY VALIDATION ==========")

    for family, relative_path in FAMILY_FILES.items():

        path = ROOT / relative_path

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(
            path,
            dtype={"sample_id": str},
        )

        if not df["sample_id"].is_unique:
            raise ValueError(
                f"{family}: Duplicate sample IDs."
            )

        if set(df["sample_id"]) != set(canonical_ids):
            raise ValueError(
                f"{family}: Sample ID mismatch."
            )

        # Align samples to the original fold assignment order.
        df = (
            df.set_index("sample_id")
            .loc[canonical_ids]
            .reset_index()
        )

        # Verify sample metadata against frozen fold records.
        for column in METADATA_COLUMNS:

            left = (
                df[column]
                .fillna("")
                .astype(str)
                .tolist()
            )

            right = (
                folds[column]
                .fillna("")
                .astype(str)
                .tolist()
            )

            if left != right:
                raise ValueError(
                    f"{family}: Metadata mismatch: {column}"
                )

        # Exclude metadata and extraction timing.
        feature_columns = [
            column
            for column in df.columns
            if column not in NON_FEATURE_COLUMNS
        ]

        expected = EXPECTED_DIMENSIONS[family]

        if len(feature_columns) != expected:
            raise ValueError(
                f"{family}: Expected {expected} features, "
                f"found {len(feature_columns)}."
            )

        X = df[feature_columns].apply(
            pd.to_numeric,
            errors="raise",
        ).to_numpy(dtype=np.float64)

        if not np.isfinite(X).all():
            raise ValueError(
                f"{family}: Non-finite feature values."
            )

        family_data[family] = X
        family_columns[family] = feature_columns

        print(
            f"{family}: {X.shape} | "
            f"Validation: PASSED"
        )

    return family_data, family_columns


# ============================================================
# 4. VERIFY COMPLETE FUSION AGAINST F07
# ============================================================

def verify_fused_features(
    folds,
    family_data,
    family_columns,
):
    """Confirm individual families reproduce frozen F07."""

    if not FUSED_PATH.exists():
        raise FileNotFoundError(FUSED_PATH)

    fused_df = pd.read_csv(
        FUSED_PATH,
        dtype={"sample_id": str},
    )

    canonical_ids = folds["sample_id"].tolist()

    fused_df = (
        fused_df.set_index("sample_id")
        .loc[canonical_ids]
        .reset_index()
    )

    for column in METADATA_COLUMNS:

        left = (
            fused_df[column]
            .fillna("")
            .astype(str)
            .tolist()
        )

        right = (
            folds[column]
            .fillna("")
            .astype(str)
            .tolist()
        )

        if left != right:
            raise ValueError(
                f"F07 metadata mismatch: {column}"
            )

    expected_columns = [
        column
        for family in FAMILY_FILES
        for column in family_columns[family]
    ]

    fused_columns = [
        column
        for column in fused_df.columns
        if column not in NON_FEATURE_COLUMNS
    ]

    if fused_columns != expected_columns:
        raise ValueError(
            "F07 feature ordering or schema mismatch."
        )

    if len(fused_columns) != 435:
        raise ValueError("F07 must contain 435 features.")

    reconstructed = np.concatenate(
        [
            family_data[family]
            for family in FAMILY_FILES
        ],
        axis=1,
    )

    original_fused = fused_df[
        fused_columns
    ].to_numpy(dtype=np.float64)

    np.testing.assert_allclose(
        reconstructed,
        original_fused,
        rtol=1e-10,
        atol=1e-10,
    )

    print("\nF07 fusion verification: PASSED")
    print("Reconstructed dimensions:", reconstructed.shape)
    print("Feature ordering: PASSED")
    print("Numerical consistency: PASSED")


# ============================================================
# 5. DEFINE THE THREE CLASSIFIERS
# ============================================================

def build_classifiers():
    """Use fixed baseline classifier configurations."""

    return {

        "M05_SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
            )),
        ]),

        "M06_RANDOM_FOREST": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_SEED,
            class_weight="balanced_subsample",
            n_jobs=-1,
        ),

        "M07_LOGISTIC_REGRESSION": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=5000,
                solver="lbfgs",
                class_weight="balanced",
                random_state=RANDOM_SEED,
            )),
        ]),
    }


# ============================================================
# 6. GENERATE ALL 15 FEATURE COMBINATIONS
# ============================================================

def build_combinations():
    """Generate all non-empty combinations of four families."""

    families = list(FAMILY_FILES.keys())

    experiments = []

    counter = 1

    for size in range(1, len(families) + 1):

        for selected in combinations(families, size):

            experiments.append({
                "combination_id": f"FC{counter:02d}",
                "families": list(selected),
                "combination_label": " + ".join(
                    family.replace("F01_", "")
                    .replace("F02_", "")
                    .replace("F04_", "")
                    .replace("F06_", "")
                    for family in selected
                ),
            })

            counter += 1

    if len(experiments) != 15:
        raise ValueError("Expected 15 feature combinations.")

    return experiments


# ============================================================
# 7. CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    """Calculate classification performance metrics."""

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision_macro": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),

        "recall_macro": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),

        "f1_macro": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),

        "f1_weighted": f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        ),
    }


# ============================================================
# 8. RUN FEATURE ABLATION
# ============================================================

def run_experiments(
    folds,
    family_data,
    family_columns,
):
    """Execute 15 feature combinations across three models."""

    classifiers = build_classifiers()
    experiments = build_combinations()

    y = folds["class_name"].to_numpy()

    validation_folds = (
        folds["validation_fold"].to_numpy()
    )

    fold_records = []
    summary_records = []
    class_records = []
    confusion_records = []

    print("\n========== EXP-L2 STARTED ==========")

    print("Feature combinations:", len(experiments))
    print("Classifiers:", len(classifiers))
    print("Validation folds:", N_SPLITS)
    print("Total model fits:", (
        len(experiments)
        * len(classifiers)
        * N_SPLITS
    ))

    for experiment in experiments:

        combination_id = experiment["combination_id"]

        selected = experiment["families"]

        label = experiment["combination_label"]

        feature_columns = [
            column
            for family in selected
            for column in family_columns[family]
        ]

        X = np.concatenate(
            [family_data[family] for family in selected],
            axis=1,
        )

        feature_count = X.shape[1]

        print("\n" + "=" * 65)
        print(combination_id, "|", label)
        print("Feature dimensions:", feature_count)
        print("=" * 65)

        for model_name, template in classifiers.items():

            print("\nRunning:", model_name)

            oof_predictions = np.full(
                len(folds),
                None,
                dtype=object,
            )

            current_fold_records = []

            total_fit_time = 0.0
            total_prediction_time = 0.0

            for fold in range(1, N_SPLITS + 1):

                train_mask = validation_folds != fold
                valid_mask = validation_folds == fold

                X_train = X[train_mask]
                X_valid = X[valid_mask]

                y_train = y[train_mask]
                y_valid = y[valid_mask]

                model = clone(template)

                start = time.perf_counter()

                model.fit(X_train, y_train)

                fit_time = time.perf_counter() - start

                start = time.perf_counter()

                predictions = model.predict(X_valid)

                prediction_time = (
                    time.perf_counter() - start
                )

                oof_predictions[valid_mask] = predictions

                metrics = calculate_metrics(
                    y_valid,
                    predictions,
                )

                record = {
                    "combination_id": combination_id,
                    "combination_label": label,
                    "model": model_name,
                    "fold": fold,
                    "feature_count": feature_count,
                    "train_samples": len(y_train),
                    "validation_samples": len(y_valid),
                    **metrics,
                    "fit_time_seconds": fit_time,
                    "prediction_time_seconds": prediction_time,
                }

                fold_records.append(record)
                current_fold_records.append(record)

                total_fit_time += fit_time
                total_prediction_time += prediction_time

                print(
                    f"Fold {fold}: "
                    f"Accuracy={metrics['accuracy']:.4f} | "
                    f"Macro-F1={metrics['f1_macro']:.4f}"
                )

            # Ensure all 395 samples have exactly one OOF prediction.
            if any(value is None for value in oof_predictions):
                raise ValueError(
                    f"{combination_id}/{model_name}: "
                    "Incomplete OOF predictions."
                )

            # Pooled OOF metrics.
            pooled_metrics = calculate_metrics(
                y,
                oof_predictions,
            )

            fold_df = pd.DataFrame(current_fold_records)

            summary = {
                "combination_id": combination_id,
                "combination_label": label,
                "families": ", ".join(selected),
                "model": model_name,
                "feature_count": feature_count,

                "total_samples": len(y),

                "mean_fold_accuracy": (
                    fold_df["accuracy"].mean()
                ),

                "std_fold_accuracy": (
                    fold_df["accuracy"].std(ddof=1)
                ),

                "mean_fold_macro_f1": (
                    fold_df["f1_macro"].mean()
                ),

                "std_fold_macro_f1": (
                    fold_df["f1_macro"].std(ddof=1)
                ),

                "mean_fold_precision_macro": (
                    fold_df["precision_macro"].mean()
                ),

                "mean_fold_recall_macro": (
                    fold_df["recall_macro"].mean()
                ),

                "mean_fold_weighted_f1": (
                    fold_df["f1_weighted"].mean()
                ),

                "pooled_oof_accuracy": (
                    pooled_metrics["accuracy"]
                ),

                "pooled_oof_precision_macro": (
                    pooled_metrics["precision_macro"]
                ),

                "pooled_oof_recall_macro": (
                    pooled_metrics["recall_macro"]
                ),

                "pooled_oof_macro_f1": (
                    pooled_metrics["f1_macro"]
                ),

                "pooled_oof_weighted_f1": (
                    pooled_metrics["f1_weighted"]
                ),

                "total_fit_time_seconds": total_fit_time,

                "total_prediction_time_seconds": (
                    total_prediction_time
                ),
            }

            summary_records.append(summary)

            # Save all out-of-fold predictions.
            oof_df = folds.copy()

            oof_df["predicted_class"] = oof_predictions

            oof_df["combination_id"] = combination_id
            oof_df["combination_label"] = label
            oof_df["model"] = model_name
            oof_df["feature_count"] = feature_count

            oof_path = (
                PREDICTION_DIR
                / f"{combination_id}__{model_name}_oof.csv"
            )

            oof_df.to_csv(
                oof_path,
                index=False,
            )

            # Pooled class-level metrics.
            report = classification_report(
                y,
                oof_predictions,
                labels=EXPECTED_CLASSES,
                target_names=EXPECTED_CLASSES,
                output_dict=True,
                zero_division=0,
            )

            for class_name in EXPECTED_CLASSES:

                class_records.append({
                    "combination_id": combination_id,
                    "combination_label": label,
                    "model": model_name,
                    "feature_count": feature_count,
                    "class_name": class_name,
                    "precision": report[class_name]["precision"],
                    "recall": report[class_name]["recall"],
                    "f1_score": report[class_name]["f1-score"],
                    "support": report[class_name]["support"],
                })

            # Pooled confusion matrix.
            matrix = confusion_matrix(
                y,
                oof_predictions,
                labels=EXPECTED_CLASSES,
            )

            for i, actual_class in enumerate(EXPECTED_CLASSES):

                for j, predicted_class in enumerate(EXPECTED_CLASSES):

                    confusion_records.append({
                        "combination_id": combination_id,
                        "model": model_name,
                        "actual_class": actual_class,
                        "predicted_class": predicted_class,
                        "count": int(matrix[i, j]),
                    })

            print(
                f"Pooled OOF Macro-F1: "
                f"{pooled_metrics['f1_macro']:.4f}"
            )

    return (
        summary_records,
        fold_records,
        class_records,
        confusion_records,
    )


# ============================================================
# 9. SAVE EXPERIMENTAL RESULTS
# ============================================================

def save_results(
    summary_records,
    fold_records,
    class_records,
    confusion_records,
):
    """Save all experimental tables."""

    summary = pd.DataFrame(summary_records)

    folds = pd.DataFrame(fold_records)

    classes = pd.DataFrame(class_records)

    confusion = pd.DataFrame(confusion_records)

    summary.to_csv(
        OUTPUT_DIR / "feature_ablation_summary.csv",
        index=False,
    )

    folds.to_csv(
        OUTPUT_DIR / "feature_ablation_fold_metrics.csv",
        index=False,
    )

    classes.to_csv(
        OUTPUT_DIR / "feature_ablation_class_metrics.csv",
        index=False,
    )

    confusion.to_csv(
        OUTPUT_DIR / "feature_ablation_confusion_matrices.csv",
        index=False,
    )

    print("\n========== RESULTS SAVED ==========")

    print("Configurations:", len(summary))
    print("Fold records:", len(folds))
    print("Class records:", len(classes))
    print("Confusion matrix cells:", len(confusion))

    print("\nTop 10 configurations:")

    print(
        summary.sort_values(
            "pooled_oof_macro_f1",
            ascending=False,
        )[
            [
                "combination_id",
                "combination_label",
                "model",
                "feature_count",
                "pooled_oof_macro_f1",
                "pooled_oof_accuracy",
            ]
        ].head(10).to_string(index=False)
    )

    return summary, classes, confusion


# ============================================================
# 10. GENERATE REPORT-READY VISUALIZATIONS
# ============================================================

def generate_visualizations(summary, classes, confusion):
    """Generate graphs for the research report."""

    print("\n========== GENERATING VISUALIZATIONS ==========")

    # --------------------------------------------------------
    # Graph 1: Macro-F1 heatmap
    # --------------------------------------------------------

    pivot = summary.pivot(
        index="combination_label",
        columns="model",
        values="pooled_oof_macro_f1",
    )

    pivot = pivot.loc[
        pivot.max(axis=1).sort_values(ascending=False).index
    ]

    fig, ax = plt.subplots(figsize=(11, 9))

    image = ax.imshow(
        pivot.to_numpy(),
        aspect="auto",
        vmin=0,
        vmax=1,
        cmap="viridis",
    )

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(
        pivot.columns,
        rotation=20,
        ha="right",
    )

    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    ax.set_title(
        "EXP-L2: Macro-F1 Across Feature Combinations"
    )

    ax.set_xlabel("Classifier")
    ax.set_ylabel("Feature combination")

    fig.colorbar(
        image,
        ax=ax,
        label="Pooled OOF Macro-F1",
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "macro_f1_feature_combination_heatmap.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Graph 2: Top 10 configurations
    # --------------------------------------------------------

    top = summary.nlargest(
        10,
        "pooled_oof_macro_f1",
    ).copy()

    top["label"] = (
        top["combination_label"]
        + " | "
        + top["model"]
    )

    top = top.sort_values("pooled_oof_macro_f1")

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.barh(
        top["label"],
        top["pooled_oof_macro_f1"],
    )

    ax.set_xlim(0, 1)

    ax.set_xlabel("Pooled OOF Macro-F1")
    ax.set_ylabel("Configuration")

    ax.set_title("EXP-L2: Top 10 Configurations")

    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "top_10_feature_configurations.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Graph 3: Best overall configuration confusion matrix
    # --------------------------------------------------------

    best = summary.loc[
        summary["pooled_oof_macro_f1"].idxmax()
    ]

    best_matrix = confusion[
        (confusion["combination_id"] == best["combination_id"])
        & (confusion["model"] == best["model"])
    ]

    matrix = best_matrix.pivot(
        index="actual_class",
        columns="predicted_class",
        values="count",
    ).reindex(
        index=EXPECTED_CLASSES,
        columns=EXPECTED_CLASSES,
    )

    fig, ax = plt.subplots(figsize=(9, 8))

    image = ax.imshow(
        matrix.to_numpy(),
        cmap="Blues",
    )

    for i in range(len(EXPECTED_CLASSES)):
        for j in range(len(EXPECTED_CLASSES)):

            ax.text(
                j,
                i,
                str(int(matrix.iloc[i, j])),
                ha="center",
                va="center",
            )

    ax.set_xticks(range(len(EXPECTED_CLASSES)))
    ax.set_xticklabels(
        EXPECTED_CLASSES,
        rotation=30,
        ha="right",
    )

    ax.set_yticks(range(len(EXPECTED_CLASSES)))
    ax.set_yticklabels(EXPECTED_CLASSES)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")

    ax.set_title(
        "Best EXP-L2 Configuration: Confusion Matrix\n"
        f"{best['combination_label']} | {best['model']}"
    )

    fig.colorbar(image, ax=ax, label="Samples")

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "best_configuration_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Graph 4: Best F1 achieved for each aesthetic class
    # --------------------------------------------------------

    best_per_class = (
        classes.sort_values("f1_score")
        .groupby("class_name")
        .tail(1)
        .set_index("class_name")
        .reindex(EXPECTED_CLASSES)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        best_per_class["class_name"],
        best_per_class["f1_score"],
    )

    ax.set_ylim(0, 1)

    ax.set_ylabel("F1-score")
    ax.set_xlabel("Aesthetic category")

    ax.set_title(
        "EXP-L2: Best Achieved F1-score by Aesthetic Category"
    )

    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "best_f1_by_aesthetic_class.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Four visualization files generated.")


# ============================================================
# 11. SAVE EXPERIMENT METADATA
# ============================================================

def save_metadata():

    metadata = {
        "experiment": "EXP-L2",
        "description": "Feature-Family Ablation Study",
        "training_samples": EXPECTED_SAMPLES,
        "feature_combinations": 15,
        "classifiers": [
            "M05_SVM_RBF",
            "M06_RANDOM_FOREST",
            "M07_LOGISTIC_REGRESSION",
        ],
        "cross_validation_folds": N_SPLITS,
        "random_seed": RANDOM_SEED,
        "total_model_fits": 225,
        "fold_source": str(FOLD_PATH.relative_to(ROOT)),
        "independent_test_used": False,
        "pca_refitted": False,
        "feature_extraction_performed": False,
        "feature_families": EXPECTED_DIMENSIONS,
        "evaluation_protocol": (
            "Frozen sample-level fold assignments; "
            "fold-specific model fitting; "
            "scaling fitted inside classifier pipelines."
        ),
    }

    with (
        OUTPUT_DIR / "feature_ablation_metadata.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("EXP-L2: FEATURE-FAMILY ABLATION STUDY")
    print("=" * 70)

    folds = load_fold_assignments()

    family_data, family_columns = load_feature_families(
        folds
    )

    verify_fused_features(
        folds,
        family_data,
        family_columns,
    )

    results = run_experiments(
        folds,
        family_data,
        family_columns,
    )

    summary, classes, confusion = save_results(
        *results
    )

    generate_visualizations(
        summary,
        classes,
        confusion,
    )

    save_metadata()

    print("\n" + "=" * 70)
    print("EXP-L2 COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print("Total configurations:", len(summary))
    print("Total model fits:", len(summary) * N_SPLITS)

    print("Output directory:", OUTPUT_DIR)

    print("Figures directory:", FIGURE_DIR)


if __name__ == "__main__":
    main()
