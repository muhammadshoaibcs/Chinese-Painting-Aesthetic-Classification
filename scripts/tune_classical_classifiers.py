
"""
Controlled hyperparameter optimization for Chinese Painting
Aesthetic Classification.

Models:
    1. SVM with RBF kernel
    2. Random Forest
    3. Logistic Regression

Protocol:
    - Training data only (395 images)
    - 435 frozen numerical features
    - Stratified 5-fold cross-validation
    - Macro-F1 optimization
    - Random seed: 42

The independent test dataset is never loaded.
"""

from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
)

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

RANDOM_SEED = 42
N_SPLITS = 5

TRAIN_PATH = Path(
    "outputs/features/fused/train_fused_features.csv"
)

OUTPUT_DIR = Path(
    "outputs/metrics/classification_tuning"
)

MODEL_DIR = Path(
    "models/classification"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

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
# 2. LOAD TRAINING DATA
# ============================================================

def load_training_data():
    """Load and validate the frozen training feature matrix."""

    print("\n========== LOADING TRAINING DATA ==========")

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    df = pd.read_csv(TRAIN_PATH)

    if len(df) != 395:
        raise ValueError(
            f"Expected 395 samples, found {len(df)}."
        )

    if not df["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs detected.")

    if not set(df["class_name"]) == set(EXPECTED_CLASSES):
        raise ValueError("Unexpected class labels.")

    if set(df["split"].unique()) != {"train"}:
        raise ValueError("Unexpected dataset split metadata.")

    feature_columns = [
        col for col in df.columns
        if col not in METADATA_COLUMNS
    ]

    if len(feature_columns) != 435:
        raise ValueError(
            f"Expected 435 features, found {len(feature_columns)}."
        )

    X = df[feature_columns].to_numpy(dtype=np.float64)
    y = df["class_name"].to_numpy()

    if not np.isfinite(X).all():
        raise ValueError("Non-finite feature values detected.")

    print("Training samples:", len(df))
    print("Numerical features:", len(feature_columns))
    print("Classes:", EXPECTED_CLASSES)
    print("Training data validation: PASSED")

    return df, X, y, feature_columns


# ============================================================
# 3. DEFINE SEARCH CONFIGURATIONS
# ============================================================

def build_search_configurations():
    """Create model pipelines and hyperparameter grids."""

    configurations = {}

    # --------------------------------------------------------
    # SVM WITH RBF KERNEL
    # --------------------------------------------------------

    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(kernel="rbf")),
    ])

    svm_grid = {
        "classifier__C": [0.1, 1, 10, 100],

        "classifier__gamma": [
            "scale",
            0.001,
            0.01,
            0.1,
        ],

        "classifier__class_weight": [
            None,
            "balanced",
        ],
    }

    configurations["SVM_RBF"] = (
        svm_pipeline,
        svm_grid,
    )

    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    rf_model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    rf_grid = {
        "max_depth": [
            None,
            10,
            20,
        ],

        "min_samples_leaf": [
            1,
            2,
            4,
        ],

        "class_weight": [
            None,
            "balanced_subsample",
        ],
    }

    configurations["RANDOM_FOREST"] = (
        rf_model,
        rf_grid,
    )

    # --------------------------------------------------------
    # LOGISTIC REGRESSION
    # --------------------------------------------------------

    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=5000,
            solver="lbfgs",
            random_state=RANDOM_SEED,
        )),
    ])

    lr_grid = {
        "classifier__C": [
            0.01,
            0.1,
            1,
            10,
            100,
        ],

        "classifier__class_weight": [
            None,
            "balanced",
        ],
    }

    configurations["LOGISTIC_REGRESSION"] = (
        lr_pipeline,
        lr_grid,
    )

    return configurations


# ============================================================
# 4. RUN GRID SEARCH
# ============================================================

def run_optimization(X, y, configurations):

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    # Materialize identical folds for every model.
    folds = list(cv.split(X, y))

    all_summaries = []

    for model_name, (model, parameter_grid) in (
        configurations.items()
    ):

        print("\n" + "=" * 70)
        print("OPTIMIZING:", model_name)
        print("=" * 70)

        start_time = time.time()

        total_configs = 1

        for values in parameter_grid.values():
            total_configs *= len(values)

        print("Parameter configurations:", total_configs)
        print("Cross-validation folds:", N_SPLITS)

        search = GridSearchCV(
            estimator=model,
            param_grid=parameter_grid,
            scoring="f1_macro",
            cv=folds,
            refit=True,
            n_jobs=1,
            verbose=1,
            error_score="raise",
            return_train_score=True,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            search.fit(X, y)

        for warning_item in caught:
            print("WARNING:", warning_item.message)

        elapsed_time = time.time() - start_time

        # Identify the best parameter configuration.
        best_index = search.best_index_

        # Extract the five individual validation scores
        # for the selected configuration.
        fold_scores = [
            float(
                search.cv_results_[
                    f"split{i}_test_score"
                ][best_index]
            )
            for i in range(N_SPLITS)
        ]


        print("\nBest parameters:")
        print(search.best_params_)

        print(
            "\nBest mean CV Macro-F1:",
            round(search.best_score_, 4),
        )

        print(
            "Best CV standard deviation:",
            round(
                search.cv_results_["std_test_score"][
                    search.best_index_
                ],
                4,
            ),
        )

        print(
            "Optimization time:",
            round(elapsed_time, 2),
            "seconds",
        )

        # ----------------------------------------------------
        # SAVE ALL GRID SEARCH RESULTS
        # ----------------------------------------------------

        results_df = pd.DataFrame(search.cv_results_)

        results_df.to_csv(
            OUTPUT_DIR / f"{model_name}_grid_results.csv",
            index=False,
        )

        # ----------------------------------------------------
        # SAVE BEST MODEL
        # ----------------------------------------------------

        model_path = MODEL_DIR / (
            f"best_{model_name.lower()}.joblib"
        )

        joblib.dump(search.best_estimator_, model_path)

        

        # ----------------------------------------------------
        # COLLECT SUMMARY
        # ----------------------------------------------------

        
        summary = {
            "model": model_name,

            "best_macro_f1_mean_cv": float(
                search.best_score_
            ),

            "best_macro_f1_std_cv": float(
                search.cv_results_["std_test_score"][best_index]
            ),

            "fold_1_macro_f1": fold_scores[0],
            "fold_2_macro_f1": fold_scores[1],
            "fold_3_macro_f1": fold_scores[2],
            "fold_4_macro_f1": fold_scores[3],
            "fold_5_macro_f1": fold_scores[4],

            "best_parameters": search.best_params_,

            "elapsed_seconds": elapsed_time,

            "saved_model": str(model_path),
        }

        all_summaries.append(summary)
    return all_summaries


# ============================================================
# 5. SAVE FINAL RESULTS
# ============================================================

def save_experiment_results(summaries, feature_columns):

    summary_df = pd.DataFrame(summaries)

    summary_df = summary_df.sort_values(
        by="best_macro_f1_mean_cv",
        ascending=False,
    ).reset_index(drop=True)

    summary_df.to_csv(
        OUTPUT_DIR / "tuning_summary.csv",
        index=False,
    )

    metadata = {
        "experiment": "Classical Classifier Hyperparameter Tuning",
        "training_samples": 395,
        "numerical_features": len(feature_columns),
        "cross_validation": "StratifiedKFold",
        "folds": N_SPLITS,
        "random_seed": RANDOM_SEED,
        "selection_metric": "Macro-F1",
        "independent_test_used": False,
        "models": [
            "SVM_RBF",
            "RANDOM_FOREST",
            "LOGISTIC_REGRESSION",
        ],
        "scikit_learn_version": sklearn.__version__,
    }

    with open(
        OUTPUT_DIR / "tuning_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    print("\n" + "=" * 70)
    print("FINAL HYPERPARAMETER OPTIMIZATION RESULTS")
    print("=" * 70)

    display_columns = [
    "model",
    "best_macro_f1_mean_cv",
    "best_macro_f1_std_cv",
    "fold_1_macro_f1",
    "fold_2_macro_f1",
    "fold_3_macro_f1",
    "fold_4_macro_f1",
    "fold_5_macro_f1",
]

    print(
        summary_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nResults directory:", OUTPUT_DIR)
    print("Model directory:", MODEL_DIR)

    print("\nOPTIMIZATION COMPLETED SUCCESSFULLY.")


# ============================================================
# 6. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "#" * 70)
    print("CHINESE PAINTING AESTHETIC CLASSIFICATION")
    print("CONTROLLED HYPERPARAMETER OPTIMIZATION")
    print("#" * 70)

    df, X, y, feature_columns = load_training_data()

    configurations = build_search_configurations()

    print(
        "\nTotal model configurations:",
        sum(
            np.prod([len(v) for v in grid.values()])
            for _, grid in configurations.values()
        ),
    )

    summaries = run_optimization(
        X,
        y,
        configurations,
    )

    save_experiment_results(
        summaries,
        feature_columns,
    )


if __name__ == "__main__":
    main()
