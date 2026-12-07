
"""
Train and evaluate classical machine learning classifiers
for Chinese Painting Aesthetic Classification.

Experiment:
    - 395 training images
    - 435 numerical features
    - 5-fold stratified cross-validation
    - 8 classifier configurations
    - Random seed: 42

The independent test dataset is not used for training,
cross-validation, or model selection.
"""

from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
import sklearn

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

RANDOM_SEED = 42
N_SPLITS = 5

TRAIN_PATH = Path(
    "outputs/features/fused/train_fused_features.csv"
)

TEST_PATH = Path(
    "outputs/features/fused/test_fused_features.csv"
)

OUTPUT_DIR = Path(
    "outputs/metrics/classification_cv"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METADATA_COLUMNS = [
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
]

EXPECTED_CLASSES = [
    "Desolate",
    "Elegant",
    "Majestic",
    "Tranquil",
    "Vibrant",
]


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

def load_and_validate_data():
    """Load feature matrices and validate their structure."""

    print("\n========== LOADING DATASETS ==========")

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    if not TEST_PATH.exists():
        raise FileNotFoundError(TEST_PATH)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    feature_columns = [
        column
        for column in train_df.columns
        if column not in METADATA_COLUMNS
    ]

    test_feature_columns = [
        column
        for column in test_df.columns
        if column not in METADATA_COLUMNS
    ]

    if feature_columns != test_feature_columns:
        raise ValueError("Training/test feature alignment failed.")

    if len(feature_columns) != 435:
        raise ValueError(
            f"Expected 435 features, found {len(feature_columns)}."
        )

    if len(train_df) != 395 or len(test_df) != 99:
        raise ValueError("Unexpected dataset dimensions.")

    if set(train_df["class_name"]) != set(EXPECTED_CLASSES):
        raise ValueError("Training class labels are incorrect.")

    if set(test_df["class_name"]) != set(EXPECTED_CLASSES):
        raise ValueError("Test class labels are incorrect.")

    if not train_df["sample_id"].is_unique:
        raise ValueError("Duplicate training sample IDs.")

    if not test_df["sample_id"].is_unique:
        raise ValueError("Duplicate test sample IDs.")

    if set(train_df["sample_id"]) & set(test_df["sample_id"]):
        raise ValueError("Training/test sample leakage detected.")

    if set(train_df["filename"]) & set(test_df["filename"]):
        raise ValueError("Training/test filename overlap detected.")

    if (
        set(train_df["original_sha256"].dropna())
        & set(test_df["original_sha256"].dropna())
    ):
        raise ValueError("Training/test image hash overlap detected.")

    X = train_df[feature_columns].to_numpy(dtype=np.float64)
    y = train_df["class_name"].to_numpy()

    if not np.isfinite(X).all():
        raise ValueError("Non-finite training features detected.")

    print("Training samples:", len(train_df))
    print("Independent test samples:", len(test_df))
    print("Numerical features:", len(feature_columns))
    print("Classes:", EXPECTED_CLASSES)
    print("Dataset validation: PASSED")

    return train_df, X, y, feature_columns


# ============================================================
# 3. DEFINE CLASSIFIERS
# ============================================================

def build_classifiers():
    """Construct the eight experimental configurations."""

    classifiers = {

        "M01_KNN_3": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=3)),
        ]),

        "M02_KNN_5": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=5)),
        ]),

        "M03_KNN_7": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=7)),
        ]),

        "M04_SVM_LINEAR": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="linear",
                C=1.0,
                class_weight="balanced",
            )),
        ]),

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

        "M08_GAUSSIAN_NB": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", GaussianNB()),
        ]),
    }

    return classifiers


# ============================================================
# 4. EVALUATION METRICS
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
# 5. STRATIFIED CROSS-VALIDATION
# ============================================================

def run_cross_validation(train_df, X, y, classifiers):
    """Evaluate all classifiers using identical CV folds."""

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    # Generate the same fold assignments for every classifier.
    folds = list(cv.split(X, y))

    fold_results = []
    summary_results = []

    for model_name, model in classifiers.items():

        print("\n" + "=" * 65)
        print("TRAINING:", model_name)
        print("=" * 65)

        start_time = time.time()

        oof_predictions = np.empty(
            len(y),
            dtype=object,
        )

        for fold_number, (train_idx, val_idx) in enumerate(
            folds,
            start=1,
        ):

            X_fold_train = X[train_idx]
            X_fold_val = X[val_idx]

            y_fold_train = y[train_idx]
            y_fold_val = y[val_idx]

            # Clone prevents models from retaining
            # information between cross-validation folds.
            fold_model = clone(model)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")

                fold_model.fit(
                    X_fold_train,
                    y_fold_train,
                )

            # Capture convergence or other model warnings.
            for warning_item in caught:
                print(
                    f"WARNING (fold {fold_number}): "
                    f"{warning_item.message}"
                )

            predictions = fold_model.predict(X_fold_val)

            oof_predictions[val_idx] = predictions

            metrics = calculate_metrics(
                y_fold_val,
                predictions,
            )

            fold_results.append({
                "model": model_name,
                "fold": fold_number,
                **metrics,
            })

            print(
                f"Fold {fold_number}: "
                f"Accuracy={metrics['accuracy']:.4f} | "
                f"Macro-F1={metrics['f1_macro']:.4f}"
            )

        elapsed_time = time.time() - start_time

        # Every training sample must receive exactly
        # one out-of-fold prediction.
        if pd.isna(oof_predictions).any():
            raise RuntimeError(
                f"Missing OOF predictions for {model_name}."
            )

        fold_df = pd.DataFrame([
            row for row in fold_results
            if row["model"] == model_name
        ])

        # Mean and standard deviation across five folds.
        summary = {
            "model": model_name,
            "accuracy_mean": fold_df["accuracy"].mean(),
            "accuracy_std": fold_df["accuracy"].std(ddof=1),
            "precision_macro_mean": fold_df["precision_macro"].mean(),
            "recall_macro_mean": fold_df["recall_macro"].mean(),
            "f1_macro_mean": fold_df["f1_macro"].mean(),
            "f1_macro_std": fold_df["f1_macro"].std(ddof=1),
            "f1_weighted_mean": fold_df["f1_weighted"].mean(),
            "training_time_seconds": elapsed_time,
        }

        summary_results.append(summary)

        # Save out-of-fold predictions.
        oof_df = train_df[
            ["sample_id", "filename", "class_name"]
        ].copy()

        oof_df["predicted_class"] = oof_predictions

        oof_df.to_csv(
            OUTPUT_DIR / f"{model_name}_oof_predictions.csv",
            index=False,
        )

        # Save pooled out-of-fold confusion matrix.
        matrix = confusion_matrix(
            y,
            oof_predictions,
            labels=EXPECTED_CLASSES,
        )

        matrix_df = pd.DataFrame(
            matrix,
            index=EXPECTED_CLASSES,
            columns=EXPECTED_CLASSES,
        )

        matrix_df.index.name = "Actual"
        matrix_df.columns.name = "Predicted"

        matrix_df.to_csv(
            OUTPUT_DIR / f"{model_name}_confusion_matrix.csv"
        )

        # Save pooled out-of-fold classification report.
        report = classification_report(
            y,
            oof_predictions,
            labels=EXPECTED_CLASSES,
            target_names=EXPECTED_CLASSES,
            output_dict=True,
            zero_division=0,
        )

        pd.DataFrame(report).transpose().to_csv(
            OUTPUT_DIR / f"{model_name}_classification_report.csv"
        )

        print(
            f"\nMean Macro-F1: "
            f"{summary['f1_macro_mean']:.4f}"
        )

        print(
            f"Elapsed time: {elapsed_time:.2f} seconds"
        )

    return fold_results, summary_results


# ============================================================
# 6. SAVE EXPERIMENT RESULTS
# ============================================================

def save_results(
    fold_results,
    summary_results,
    feature_columns,
):
    """Save all cross-validation results and metadata."""

    fold_df = pd.DataFrame(fold_results)

    summary_df = pd.DataFrame(summary_results)

    # Sort models using Macro-F1 as primary criterion.
    summary_df = summary_df.sort_values(
        by=["f1_macro_mean", "accuracy_mean"],
        ascending=False,
    ).reset_index(drop=True)

    fold_df.to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "cv_summary.csv",
        index=False,
    )

    experiment_metadata = {
        "experiment": "Classical ML Classification",
        "project": "Chinese Painting Aesthetic Classification",
        "random_seed": RANDOM_SEED,
        "cross_validation": "StratifiedKFold",
        "number_of_folds": N_SPLITS,
        "training_samples": 395,
        "independent_test_samples": 99,
        "numerical_features": len(feature_columns),
        "classes": EXPECTED_CLASSES,
        "scikit_learn_version": sklearn.__version__,
        "selection_metric": "Macro-F1",
        "independent_test_used_for_training": False,
        "independent_test_used_for_model_selection": False,
        "models": summary_df["model"].tolist(),
    }

    with open(
        OUTPUT_DIR / "experiment_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            experiment_metadata,
            file,
            indent=4,
        )

    print("\n========== FINAL CLASSIFICATION RESULTS ==========")

    display_columns = [
        "model",
        "accuracy_mean",
        "f1_macro_mean",
        "f1_macro_std",
        "f1_weighted_mean",
    ]

    print(
        summary_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nResults saved in:", OUTPUT_DIR)

    print("\n========== EXPERIMENT COMPLETED ==========")


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():

    print("\n")
    print("#" * 65)
    print("CHINESE PAINTING AESTHETIC CLASSIFICATION")
    print("CLASSICAL MACHINE LEARNING EXPERIMENT")
    print("#" * 65)

    train_df, X, y, feature_columns = (
        load_and_validate_data()
    )

    classifiers = build_classifiers()

    print("\nNumber of model configurations:", len(classifiers))

    fold_results, summary_results = run_cross_validation(
        train_df,
        X,
        y,
        classifiers,
    )

    save_results(
        fold_results,
        summary_results,
        feature_columns,
    )


if __name__ == "__main__":
    main()
