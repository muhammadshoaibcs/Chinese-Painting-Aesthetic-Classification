
"""
EXP-L3: Nested SVM Hyperparameter Optimization

Chinese Painting Aesthetic Classification.

Candidates:
    FC10: Composition + Structural
    FC14: Texture + Composition + Structural
    FC13: Color + Composition + Structural
    FC15: Full 435-dimensional fusion

Protocol:
    Outer: Original frozen five-fold assignments.
    Inner: Four-fold stratified CV.
    Objective: Macro-F1.
    Preprocessing: StandardScaler inside Pipeline.

Independent test data is never accessed.
"""

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SEED = 42

OUTER_FOLDS = 5
INNER_FOLDS = 4

CLASSES = [
    "Desolate",
    "Elegant",
    "Majestic",
    "Tranquil",
    "Vibrant",
]

FAMILY_FILES = {
    "COLOR": "outputs/features/color/train_color_features.csv",
    "TEXTURE": "outputs/features/texture/train_texture_features.csv",
    "COMPOSITION": "outputs/features/composition/train_composition_features.csv",
    "STRUCTURAL": "outputs/features/structural_reduced/train_structural_reduced_features.csv",
}

EXPECTED_DIMENSIONS = {
    "COLOR": 91,
    "TEXTURE": 70,
    "COMPOSITION": 160,
    "STRUCTURAL": 114,
}

FOLD_PATH = (
    ROOT
    / "outputs/metrics/original_cuc_comparison/"
    "cv_fold_assignments.csv"
)

OUTPUT_DIR = ROOT / "outputs/metrics/nested_svm_optimization"

FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES = {
    "FC10": ["COMPOSITION", "STRUCTURAL"],
    "FC14": ["TEXTURE", "COMPOSITION", "STRUCTURAL"],
    "FC13": ["COLOR", "COMPOSITION", "STRUCTURAL"],
    "FC15": ["COLOR", "TEXTURE", "COMPOSITION", "STRUCTURAL"],
}

NON_FEATURE_COLUMNS = {
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
    "extraction_time_ms",
}

PARAM_GRID = {
    "classifier__C": [0.1, 1, 10, 100],
    "classifier__gamma": [
        "scale",
        0.0001,
        0.001,
        0.01,
    ],
}


# ============================================================
# 2. LOAD FROZEN FOLDS
# ============================================================

def load_folds():

    folds = pd.read_csv(
        FOLD_PATH,
        dtype={"sample_id": str},
    )

    if len(folds) != 395:
        raise ValueError("Expected 395 training samples.")

    if not folds["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs.")

    if set(folds["validation_fold"]) != set(range(1, 6)):
        raise ValueError("Invalid original fold assignments.")

    if set(folds["class_name"]) != set(CLASSES):
        raise ValueError("Unexpected class labels.")

    print("\nOriginal fold assignments: VERIFIED")

    return folds.reset_index(drop=True)


# ============================================================
# 3. LOAD FEATURE FAMILIES
# ============================================================

def load_features(folds):

    ids = folds["sample_id"].tolist()

    arrays = {}

    for family, relative_path in FAMILY_FILES.items():

        df = pd.read_csv(
            ROOT / relative_path,
            dtype={"sample_id": str},
        )

        if not df["sample_id"].is_unique:
            raise ValueError(f"{family}: Duplicate IDs.")

        df = (
            df.set_index("sample_id")
            .loc[ids]
            .reset_index()
        )

        if list(df["class_name"]) != list(folds["class_name"]):
            raise ValueError(f"{family}: Label mismatch.")

        columns = [
            col for col in df.columns
            if col not in NON_FEATURE_COLUMNS
        ]

        if len(columns) != EXPECTED_DIMENSIONS[family]:
            raise ValueError(f"{family}: Dimension mismatch.")

        X = df[columns].apply(
            pd.to_numeric,
            errors="raise",
        ).to_numpy(dtype=np.float64)

        if not np.isfinite(X).all():
            raise ValueError(f"{family}: Invalid features.")

        arrays[family] = X

        print(f"{family}: {X.shape} VERIFIED")

    return arrays


# ============================================================
# 4. CLASSIFIER PIPELINE
# ============================================================

def create_pipeline():

    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            class_weight="balanced",
        )),
    ])


# ============================================================
# 5. METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision_macro": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0,
        ),

        "recall_macro": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0,
        ),

        "macro_f1": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0,
        ),

        "weighted_f1": f1_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0,
        ),
    }


# ============================================================
# 6. NESTED CROSS-VALIDATION
# ============================================================

def run_nested_experiments(folds, arrays):

    y = folds["class_name"].to_numpy()

    outer_assignment = (
        folds["validation_fold"].to_numpy()
    )

    fold_records = []
    summary_records = []
    class_records = []
    confusion_records = []
    parameter_records = []

    prediction_frames = []

    total_start = time.perf_counter()

    print("\n========== EXP-L3 STARTED ==========")

    for candidate, families in CANDIDATES.items():

        X = np.concatenate(
            [arrays[name] for name in families],
            axis=1,
        )

        print("\n" + "=" * 65)
        print(candidate, "|", " + ".join(families))
        print("Features:", X.shape[1])
        print("=" * 65)

        predictions = {
            "FIXED": np.full(len(y), None, dtype=object),
            "TUNED": np.full(len(y), None, dtype=object),
        }

        for outer_fold in range(1, OUTER_FOLDS + 1):

            train_mask = outer_assignment != outer_fold
            valid_mask = outer_assignment == outer_fold

            X_train = X[train_mask]
            X_valid = X[valid_mask]

            y_train = y[train_mask]
            y_valid = y[valid_mask]

            # ------------------------------------------------
            # Fixed baseline
            # ------------------------------------------------

            fixed_model = create_pipeline()

            fixed_model.set_params(
                classifier__C=1.0,
                classifier__gamma="scale",
            )

            fixed_start = time.perf_counter()

            fixed_model.fit(X_train, y_train)

            fixed_time = (
                time.perf_counter() - fixed_start
            )

            fixed_predictions = fixed_model.predict(X_valid)

            predictions["FIXED"][valid_mask] = (
                fixed_predictions
            )

            fixed_metrics = calculate_metrics(
                y_valid,
                fixed_predictions,
            )

            fold_records.append({
                "candidate": candidate,
                "method": "FIXED",
                "fold": outer_fold,
                "feature_count": X.shape[1],
                **fixed_metrics,
                "fit_time_seconds": fixed_time,
            })

            # ------------------------------------------------
            # Inner hyperparameter optimization
            # ------------------------------------------------

            inner_cv = StratifiedKFold(
                n_splits=INNER_FOLDS,
                shuffle=True,
                random_state=SEED,
            )

            search = GridSearchCV(
                estimator=create_pipeline(),
                param_grid=PARAM_GRID,
                scoring="f1_macro",
                cv=inner_cv,
                refit=True,
                n_jobs=-1,
                error_score="raise",
                return_train_score=False,
            )

            tuning_start = time.perf_counter()

            search.fit(X_train, y_train)

            tuning_time = (
                time.perf_counter() - tuning_start
            )

            best_model = search.best_estimator_

            tuned_predictions = best_model.predict(X_valid)

            predictions["TUNED"][valid_mask] = (
                tuned_predictions
            )

            tuned_metrics = calculate_metrics(
                y_valid,
                tuned_predictions,
            )

            fold_records.append({
                "candidate": candidate,
                "method": "TUNED",
                "fold": outer_fold,
                "feature_count": X.shape[1],
                **tuned_metrics,
                "fit_time_seconds": tuning_time,
            })

            parameter_records.append({
                "candidate": candidate,
                "outer_fold": outer_fold,
                "inner_best_macro_f1": search.best_score_,
                "best_C": search.best_params_[
                    "classifier__C"
                ],
                "best_gamma": search.best_params_[
                    "classifier__gamma"
                ],
                "tuning_time_seconds": tuning_time,
            })

            print(
                f"Fold {outer_fold} | "
                f"Fixed F1={fixed_metrics['macro_f1']:.4f} | "
                f"Tuned F1={tuned_metrics['macro_f1']:.4f} | "
                f"Best params={search.best_params_}"
            )

        # ----------------------------------------------------
        # Complete OOF evaluation
        # ----------------------------------------------------

        for method in ["FIXED", "TUNED"]:

            oof = predictions[method]

            if any(value is None for value in oof):
                raise ValueError("Incomplete OOF predictions.")

            pooled = calculate_metrics(y, oof)

            candidate_folds = pd.DataFrame([
                row for row in fold_records
                if row["candidate"] == candidate
                and row["method"] == method
            ])

            summary_records.append({
                "candidate": candidate,
                "families": " + ".join(families),
                "method": method,
                "feature_count": X.shape[1],
                **{
                    f"pooled_{key}": value
                    for key, value in pooled.items()
                },
                "mean_fold_macro_f1": (
                    candidate_folds["macro_f1"].mean()
                ),
                "std_fold_macro_f1": (
                    candidate_folds["macro_f1"].std(ddof=1)
                ),
            })

            report = classification_report(
                y,
                oof,
                labels=CLASSES,
                output_dict=True,
                zero_division=0,
            )

            for class_name in CLASSES:

                class_records.append({
                    "candidate": candidate,
                    "method": method,
                    "class_name": class_name,
                    "precision": report[class_name]["precision"],
                    "recall": report[class_name]["recall"],
                    "f1_score": report[class_name]["f1-score"],
                    "support": report[class_name]["support"],
                })

            matrix = confusion_matrix(
                y,
                oof,
                labels=CLASSES,
            )

            for i, actual in enumerate(CLASSES):
                for j, predicted in enumerate(CLASSES):

                    confusion_records.append({
                        "candidate": candidate,
                        "method": method,
                        "actual_class": actual,
                        "predicted_class": predicted,
                        "count": int(matrix[i, j]),
                    })

            frame = folds[
                ["sample_id", "class_name", "validation_fold"]
            ].copy()

            frame["candidate"] = candidate
            frame["method"] = method
            frame["predicted_class"] = oof

            prediction_frames.append(frame)

    print(
        "\nTotal experiment time:",
        round(time.perf_counter() - total_start, 2),
        "seconds",
    )

    return (
        summary_records,
        fold_records,
        class_records,
        confusion_records,
        parameter_records,
        prediction_frames,
    )


# ============================================================
# 7. SAVE RESULTS
# ============================================================

def save_results(results):

    (
        summary_records,
        fold_records,
        class_records,
        confusion_records,
        parameter_records,
        prediction_frames,
    ) = results

    summary = pd.DataFrame(summary_records)

    summary.to_csv(
        OUTPUT_DIR / "nested_svm_summary.csv",
        index=False,
    )

    pd.DataFrame(fold_records).to_csv(
        OUTPUT_DIR / "nested_svm_fold_metrics.csv",
        index=False,
    )

    pd.DataFrame(class_records).to_csv(
        OUTPUT_DIR / "nested_svm_class_metrics.csv",
        index=False,
    )

    pd.DataFrame(confusion_records).to_csv(
        OUTPUT_DIR / "nested_svm_confusion_matrices.csv",
        index=False,
    )

    pd.DataFrame(parameter_records).to_csv(
        OUTPUT_DIR / "nested_svm_best_parameters.csv",
        index=False,
    )

    pd.concat(
        prediction_frames,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "nested_svm_oof_predictions.csv",
        index=False,
    )

    print("\n========== NESTED SVM RESULTS ==========")

    print(
        summary.sort_values(
            "pooled_macro_f1",
            ascending=False,
        ).to_string(index=False)
    )

    return summary


# ============================================================
# 8. VISUALIZATIONS
# ============================================================

def generate_graphs(summary):

    pivot = summary.pivot(
        index="candidate",
        columns="method",
        values="pooled_macro_f1",
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    pivot.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Pooled OOF Macro-F1")
    ax.set_xlabel("Feature configuration")
    ax.set_title("EXP-L3: Fixed vs Nested-Tuned SVM")

    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "fixed_vs_tuned_macro_f1.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Class-wise F1 for the best tuned configuration.
    classes = pd.read_csv(
        OUTPUT_DIR / "nested_svm_class_metrics.csv"
    )

    best_candidate = (
        summary[
            summary["method"] == "TUNED"
        ]
        .sort_values(
            "pooled_macro_f1",
            ascending=False,
        )
        .iloc[0]["candidate"]
    )

    best_classes = classes[
        (classes["candidate"] == best_candidate)
        & (classes["method"] == "TUNED")
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        best_classes["class_name"],
        best_classes["f1_score"],
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("F1-score")
    ax.set_title(
        f"EXP-L3: Class-wise F1 — {best_candidate}"
    )

    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "best_tuned_class_f1.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nEXP-L3 visualizations generated.")


# ============================================================
# 9. MAIN
# ============================================================

def main():

    folds = load_folds()

    arrays = load_features(folds)

    results = run_nested_experiments(
        folds,
        arrays,
    )

    summary = save_results(results)

    generate_graphs(summary)

    metadata = {
        "experiment": "EXP-L3",
        "method": "Nested SVM Hyperparameter Optimization",
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "candidate_combinations": list(CANDIDATES),
        "training_samples": len(folds),
        "independent_test_used": False,
        "pca_refitted": False,
        "feature_extraction_performed": False,
        "optimization_metric": "Macro-F1",
        "parameter_grid": {
            "C": [0.1, 1, 10, 100],
            "gamma": [
                "scale",
                0.0001,
                0.001,
                0.01,
            ],
            "class_weight": ["balanced"],
        },
    }

    with (
        OUTPUT_DIR / "nested_svm_metadata.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    print("\n========== EXP-L3 COMPLETED ==========")
    print("Output:", OUTPUT_DIR)
    print("Figures:", FIGURE_DIR)


if __name__ == "__main__":
    main()
