
"""
Independent test evaluation for Chinese Painting
Aesthetic Classification.

Models:
    1. Optimized Random Forest
    2. Optimized SVM RBF
    3. Optimized Logistic Regression

Evaluation:
    - Independent test dataset: 99 images
    - Numerical features: 435
    - Five aesthetic categories
    - Accuracy, Precision, Recall, Macro-F1, Weighted-F1
    - Per-class classification reports
    - Confusion matrices
    - Prediction scores and score margins

IMPORTANT:
    No model fitting, feature scaling, or hyperparameter
    optimization is performed in this script.
"""

from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

TEST_PATH = Path(
    "outputs/features/fused/test_fused_features.csv"
)

TRAIN_PATH = Path(
    "outputs/features/fused/train_fused_features.csv"
)

MODEL_DIR = Path("models/classification")

OUTPUT_DIR = Path(
    "outputs/metrics/independent_test"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_CLASSES = [
    "Desolate",
    "Elegant",
    "Majestic",
    "Tranquil",
    "Vibrant",
]

METADATA_COLUMNS = [
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
]

MODEL_PATHS = {
    "RANDOM_FOREST":
        MODEL_DIR / "best_random_forest.joblib",

    "SVM_RBF":
        MODEL_DIR / "best_svm_rbf.joblib",

    "LOGISTIC_REGRESSION":
        MODEL_DIR / "best_logistic_regression.joblib",
}


# ============================================================
# 2. LOAD AND VALIDATE INDEPENDENT TEST DATA
# ============================================================

def load_test_data():
    """Load and validate the frozen independent test dataset."""

    print("\n========== LOADING INDEPENDENT TEST DATA ==========")

    if not TEST_PATH.exists():
        raise FileNotFoundError(TEST_PATH)

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    test_df = pd.read_csv(TEST_PATH)

    # Read training column names only.
    # No training samples are used for evaluation.
    train_columns = pd.read_csv(
        TRAIN_PATH,
        nrows=0,
    ).columns.tolist()

    feature_columns = [
        col for col in test_df.columns
        if col not in METADATA_COLUMNS
    ]

    train_features = [
        col for col in train_columns
        if col not in METADATA_COLUMNS
    ]

    if feature_columns != train_features:
        raise ValueError(
            "Training/test feature alignment failed."
        )

    if len(test_df) != 99:
        raise ValueError(
            f"Expected 99 test samples, found {len(test_df)}."
        )

    if len(feature_columns) != 435:
        raise ValueError(
            f"Expected 435 features, found {len(feature_columns)}."
        )

    if set(test_df["split"].unique()) != {"test"}:
        raise ValueError("Incorrect independent test split.")

    if not test_df["sample_id"].is_unique:
        raise ValueError("Duplicate test sample IDs.")

    if not test_df["filename"].is_unique:
        raise ValueError("Duplicate test filenames.")

    if set(test_df["class_name"]) != set(EXPECTED_CLASSES):
        raise ValueError("Unexpected test class labels.")

    X_test = test_df[feature_columns].to_numpy(
        dtype=np.float64
    )

    y_test = test_df["class_name"].to_numpy()

    if not np.isfinite(X_test).all():
        raise ValueError("Non-finite test features detected.")

    print("Test samples:", len(test_df))
    print("Numerical features:", len(feature_columns))
    print("Classes:", EXPECTED_CLASSES)
    print("Test data validation: PASSED")

    print("\nTest class distribution:")
    print(test_df["class_name"].value_counts().sort_index())

    return test_df, X_test, y_test, feature_columns


# ============================================================
# 3. EVALUATE ONE MODEL
# ============================================================

def evaluate_model(
    model_name,
    model_path,
    test_df,
    X_test,
    y_test,
):
    """Evaluate a saved model without retraining."""

    print("\n" + "=" * 70)
    print("INDEPENDENT EVALUATION:", model_name)
    print("=" * 70)

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    model = joblib.load(model_path)

    # Validate classifier classes.
    if list(model.classes_) != EXPECTED_CLASSES:
        raise ValueError(
            f"Unexpected model class order: {model.classes_}"
        )

    # Predict test classes.
    start_time = time.time()

    y_pred = model.predict(X_test)

    elapsed = time.time() - start_time

    # --------------------------------------------------------
    # CALCULATE CLASSIFICATION METRICS
    # --------------------------------------------------------

    metrics = {
        "model": model_name,

        "accuracy": accuracy_score(
            y_test,
            y_pred,
        ),

        "precision_macro": precision_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0,
        ),

        "recall_macro": recall_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0,
        ),

        "f1_macro": f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0,
        ),

        "f1_weighted": f1_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0,
        ),

        "prediction_time_seconds": elapsed,
    }

    # --------------------------------------------------------
    # GENERATE CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(
        y_test,
        y_pred,
        labels=EXPECTED_CLASSES,
        target_names=EXPECTED_CLASSES,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        OUTPUT_DIR / f"{model_name}_classification_report.csv"
    )

    # --------------------------------------------------------
    # GENERATE CONFUSION MATRIX
    # --------------------------------------------------------

    matrix = confusion_matrix(
        y_test,
        y_pred,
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

    # --------------------------------------------------------
    # GENERATE PREDICTION SCORES
    # --------------------------------------------------------

    if hasattr(model, "predict_proba"):

        scores = model.predict_proba(X_test)

        score_type = "class_probability"

    elif hasattr(model, "decision_function"):

        scores = model.decision_function(X_test)

        score_type = "decision_function_score"

    else:

        raise ValueError(
            f"{model_name} does not provide prediction scores."
        )

    if scores.ndim != 2 or scores.shape[1] != len(EXPECTED_CLASSES):
        raise ValueError(
            f"Unexpected score dimensions: {scores.shape}"
        )

    # Sort each sample's class scores.
    sorted_scores = np.sort(scores, axis=1)

    top_score = sorted_scores[:, -1]
    second_score = sorted_scores[:, -2]

    score_margin = top_score - second_score

    predicted_indices = np.argmax(scores, axis=1)

    predicted_score = scores[
        np.arange(len(y_pred)),
        predicted_indices,
    ]

    predictions_df = test_df[
        [
            "sample_id",
            "filename",
            "class_name",
        ]
    ].copy()

    predictions_df["predicted_class"] = y_pred

    predictions_df["correct_prediction"] = (
        y_test == y_pred
    )

    predictions_df["score_type"] = score_type

    predictions_df["predicted_class_score"] = (
        predicted_score
    )

    predictions_df["top_two_score_margin"] = (
        score_margin
    )

    # Store all five class scores.
    for index, class_name in enumerate(EXPECTED_CLASSES):

        predictions_df[
            f"score_{class_name.lower()}"
        ] = scores[:, index]

    predictions_df.to_csv(
        OUTPUT_DIR / f"{model_name}_predictions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\nClassification metrics:")

    for key, value in metrics.items():

        if isinstance(value, (float, np.floating)):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print("\nClassification report:")
    print(report_df.round(4).to_string())

    print("\nConfusion matrix:")
    print(matrix_df.to_string())

    print("\nPrediction score type:", score_type)

    return metrics


# ============================================================
# 4. MAIN EVALUATION
# ============================================================

def main():

    print("\n" + "#" * 70)
    print("CHINESE PAINTING AESTHETIC CLASSIFICATION")
    print("FINAL INDEPENDENT TEST EVALUATION")
    print("#" * 70)

    test_df, X_test, y_test, feature_columns = (
        load_test_data()
    )

    all_results = []

    for model_name, model_path in MODEL_PATHS.items():

        metrics = evaluate_model(
            model_name,
            model_path,
            test_df,
            X_test,
            y_test,
        )

        all_results.append(metrics)

    # --------------------------------------------------------
    # SAVE COMPARATIVE RESULTS
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_results)

    results_df = results_df.sort_values(
        by="f1_macro",
        ascending=False,
    ).reset_index(drop=True)

    results_df.to_csv(
        OUTPUT_DIR / "independent_test_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # SAVE EXPERIMENT METADATA
    # --------------------------------------------------------

    metadata = {
        "experiment": "Independent Test Evaluation",
        "training_samples": 395,
        "independent_test_samples": len(test_df),
        "numerical_features": len(feature_columns),
        "number_of_classes": len(EXPECTED_CLASSES),
        "classes": EXPECTED_CLASSES,
        "models_evaluated": list(MODEL_PATHS.keys()),
        "independent_test_used_for_training": False,
        "independent_test_used_for_model_selection": False,
        "feature_scaling_refitted": False,
        "cross_validation_performed": False,
        "scikit_learn_version": sklearn.__version__,
    }

    with open(
        OUTPUT_DIR / "evaluation_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # FINAL COMPARISON
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL INDEPENDENT TEST COMPARISON")
    print("=" * 75)

    display_columns = [
        "model",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nResults saved in:", OUTPUT_DIR)

    print("\nINDEPENDENT TEST EVALUATION COMPLETED.")


if __name__ == "__main__":
    main()
