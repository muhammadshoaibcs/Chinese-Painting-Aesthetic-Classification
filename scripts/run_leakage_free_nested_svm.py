
"""
EXP-L3-R: Leakage-Free Nested SVM Optimization

Chinese Painting Aesthetic Classification.

Feature configurations:
    FC10: Composition + Structural
    FC14: Texture + Composition + Structural
    FC13: Color + Composition + Structural
    FC15: Color + Texture + Composition + Structural

Methodology:
    Outer CV: Original frozen five-fold assignments.
    Inner CV: Stratified four-fold CV.
    PCA: Fitted separately inside every training partition.
    Scaling: Fitted separately inside every training partition.
    Classifier: SVM with RBF kernel.
    Optimization: Inner validation Macro-F1.

Important:
    - Original 395 training samples only.
    - Independent 99-image test set is never accessed.
    - Existing PCA model is not modified.
    - Existing feature extraction is not repeated.
    - Original HOG descriptors are reused.
"""

from pathlib import Path
from itertools import product
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from scripts.extract_f06_test_features import load_verified_pca


# ============================================================
# 1. PROJECT CONFIGURATION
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

# Original training feature files.
FAMILY_FILES = {
    "COLOR": (
        "outputs/features/color/"
        "train_color_features.csv"
    ),
    "TEXTURE": (
        "outputs/features/texture/"
        "train_texture_features.csv"
    ),
    "COMPOSITION": (
        "outputs/features/composition/"
        "train_composition_features.csv"
    ),
}

RAW_STRUCTURAL_PATH = (
    ROOT
    / "outputs/features/structural/"
    / "train_structural_features.csv"
)

REDUCED_STRUCTURAL_PATH = (
    ROOT
    / "outputs/features/structural_reduced/"
    / "train_structural_reduced_features.csv"
)

FOLD_PATH = (
    ROOT
    / "outputs/metrics/original_cuc_comparison/"
    / "cv_fold_assignments.csv"
)

# Keep previous EXP-L3 results intact.
OUTPUT_DIR = (
    ROOT
    / "outputs/metrics/"
    / "nested_svm_optimization_leakage_free"
)

FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FEATURE CONFIGURATIONS
# ============================================================

CANDIDATES = {
    "FC10": [
        "COMPOSITION",
        "STRUCTURAL",
    ],

    "FC14": [
        "TEXTURE",
        "COMPOSITION",
        "STRUCTURAL",
    ],

    "FC13": [
        "COLOR",
        "COMPOSITION",
        "STRUCTURAL",
    ],

    "FC15": [
        "COLOR",
        "TEXTURE",
        "COMPOSITION",
        "STRUCTURAL",
    ],
}

EXPECTED_DIMENSIONS = {
    "COLOR": 91,
    "TEXTURE": 70,
    "COMPOSITION": 160,
    "STRUCTURAL": 114,
}

# Exclude metadata when selecting feature columns.
META_COLUMNS = {
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
    "extraction_time_ms",
}

# SVM optimization grid.
C_VALUES = [0.1, 1, 10, 100]

GAMMA_VALUES = [
    "scale",
    0.0001,
    0.001,
    0.01,
]

PARAMETER_GRID = list(
    product(C_VALUES, GAMMA_VALUES)
)

FIXED_PARAMETERS = {
    "C": 1,
    "gamma": "scale",
}


# ============================================================
# 3. LOAD ORIGINAL FROZEN FOLD ASSIGNMENTS
# ============================================================

def load_folds():
    """Load and verify the original five-fold assignments."""

    folds = pd.read_csv(
        FOLD_PATH,
        dtype={"sample_id": str},
    )

    if len(folds) != 395:
        raise ValueError(
            "Expected exactly 395 training samples."
        )

    if not folds["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs.")

    if set(folds["validation_fold"]) != set(
        range(1, OUTER_FOLDS + 1)
    ):
        raise ValueError(
            "Unexpected validation fold assignments."
        )

    if set(folds["class_name"]) != set(CLASSES):
        raise ValueError("Unexpected class labels.")

    if folds["class_name"].isna().any():
        raise ValueError("Missing class labels.")

    print("\nOriginal fold assignments: VERIFIED")
    print("Training samples:", len(folds))
    print(
        "Fold distribution:",
        folds["validation_fold"].value_counts()
        .sort_index().to_dict()
    )

    return folds.reset_index(drop=True)


# ============================================================
# 4. LOAD AND ALIGN FEATURE FAMILIES
# ============================================================

def load_feature_table(relative_path, folds):
    """Load a feature table and align it to frozen sample IDs."""

    path = ROOT / relative_path

    df = pd.read_csv(
        path,
        dtype={"sample_id": str},
    )

    if not df["sample_id"].is_unique:
        raise ValueError(
            f"Duplicate sample IDs in {path.name}."
        )

    if set(df["sample_id"]) != set(folds["sample_id"]):
        raise ValueError(
            f"Sample ID mismatch in {path.name}."
        )

    df = (
        df.set_index("sample_id")
        .loc[folds["sample_id"]]
        .reset_index()
    )

    if list(df["class_name"]) != list(folds["class_name"]):
        raise ValueError(
            f"Label mismatch in {path.name}."
        )

    return df


def load_regular_features(folds):
    """Load color, texture and composition features."""

    arrays = {}

    for family, relative_path in FAMILY_FILES.items():

        df = load_feature_table(
            relative_path,
            folds,
        )

        columns = [
            col for col in df.columns
            if col not in META_COLUMNS
        ]

        expected = EXPECTED_DIMENSIONS[family]

        if len(columns) != expected:
            raise ValueError(
                f"{family}: Expected {expected} features, "
                f"found {len(columns)}."
            )

        X = df[columns].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(X).all():
            raise ValueError(
                f"{family}: Non-finite feature values."
            )

        arrays[family] = X

        print(
            f"{family}: {X.shape} VERIFIED"
        )

    return arrays


# ============================================================
# 5. LOAD ORIGINAL RAW STRUCTURAL DESCRIPTORS
# ============================================================

def load_raw_structural_features(folds):
    """
    Load original HOG descriptors and 14 retained features.

    The existing reduced PCA CSV is used only to establish
    the original retained feature ordering.
    """

    raw = load_feature_table(
        str(RAW_STRUCTURAL_PATH.relative_to(ROOT)),
        folds,
    )

    reduced = load_feature_table(
        str(REDUCED_STRUCTURAL_PATH.relative_to(ROOT)),
        folds,
    )

    raw_columns = [
        col for col in raw.columns
        if col not in META_COLUMNS
    ]

    reduced_columns = [
        col for col in reduced.columns
        if col not in META_COLUMNS
    ]

    hog_pca_columns = [
        col for col in reduced_columns
        if col.startswith("pca_component_")
    ]

    retained_columns = [
        col for col in reduced_columns
        if not col.startswith("pca_component_")
    ]

    if len(raw_columns) != 34610:
        raise ValueError(
            "Expected 34,610 raw structural descriptors."
        )

    if len(hog_pca_columns) != 100:
        raise ValueError(
            "Expected 100 original PCA component columns."
        )

    if len(retained_columns) != 14:
        raise ValueError(
            "Expected 14 retained structural features."
        )

    # Load the verified original PCA model.
    # Its fitted transformation will NOT be reused.
    original_pca, hog_columns = load_verified_pca()

    if original_pca.n_components_ != 100:
        raise ValueError(
            "Original PCA component mismatch."
        )

    if original_pca.n_features_in_ != 34596:
        raise ValueError(
            "Original PCA input dimension mismatch."
        )

    if len(hog_columns) != 34596:
        raise ValueError(
            "Unexpected HOG column count."
        )

    # Verify every original HOG column exists.
    missing_hog = [
        col for col in hog_columns
        if col not in raw_columns
    ]

    if missing_hog:
        raise ValueError(
            f"Missing HOG columns: {missing_hog[:5]}"
        )

    # Verify all retained columns exist.
    missing_retained = [
        col for col in retained_columns
        if col not in raw_columns
    ]

    if missing_retained:
        raise ValueError(
            f"Missing retained columns: {missing_retained}"
        )

    # Ensure HOG and retained features cover the raw schema.
    if (
        len(set(hog_columns + retained_columns)) != 34610
        or set(hog_columns + retained_columns)
        != set(raw_columns)
    ):
        raise ValueError(
            "Raw structural feature schema mismatch."
        )

    raw_hog = raw[hog_columns].to_numpy(
        dtype=np.float64
    )

    raw_retained = raw[retained_columns].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(raw_hog).all():
        raise ValueError("Invalid raw HOG values.")

    if not np.isfinite(raw_retained).all():
        raise ValueError("Invalid retained features.")

    # Preserve the original PCA configuration.
    pca_parameters = original_pca.get_params()

    print("\n========== RAW STRUCTURAL FEATURES ==========")
    print("Raw HOG:", raw_hog.shape)
    print("Retained descriptors:", raw_retained.shape)
    print("PCA solver:", pca_parameters["svd_solver"])
    print("PCA random state:", pca_parameters["random_state"])
    print("PCA components:", pca_parameters["n_components"])
    print("PCA configuration: VERIFIED")

    return (
        raw_hog,
        raw_retained,
        pca_parameters,
    )


# ============================================================
# 6. FOLD-SPECIFIC PCA
# ============================================================

def fit_fold_pca(
    fit_indices,
    transform_indices,
    raw_hog,
    raw_retained,
    pca_parameters,
):
    """
    Fit PCA using training indices only.

    Apply the fitted transformation to training and
    validation samples.

    Returns:
        training_structural_features
        validation_structural_features
        PCA audit information
    """

    pca = PCA(**pca_parameters)

    # Fit only on the current training partition.
    pca.fit(
        raw_hog[fit_indices]
    )

    # Transform the training partition.
    train_pca = pca.transform(
        raw_hog[fit_indices]
    )

    # Transform validation without fitting.
    valid_pca = pca.transform(
        raw_hog[transform_indices]
    )

    # Append the original 14 retained features.
    train_structural = np.concatenate(
        [
            train_pca,
            raw_retained[fit_indices],
        ],
        axis=1,
    )

    valid_structural = np.concatenate(
        [
            valid_pca,
            raw_retained[transform_indices],
        ],
        axis=1,
    )

    if train_structural.shape[1] != 114:
        raise ValueError(
            "Invalid training structural dimensions."
        )

    if valid_structural.shape[1] != 114:
        raise ValueError(
            "Invalid validation structural dimensions."
        )

    if not np.isfinite(train_structural).all():
        raise ValueError(
            "Invalid transformed training features."
        )

    if not np.isfinite(valid_structural).all():
        raise ValueError(
            "Invalid transformed validation features."
        )

    audit = {
        "fit_samples": len(fit_indices),
        "transform_samples": len(transform_indices),
        "pca_components": pca.n_components_,
        "pca_input_features": pca.n_features_in_,
        "explained_variance": float(
            pca.explained_variance_ratio_.sum()
        ),
        "pca_random_state": pca.random_state,
        "pca_solver": pca.svd_solver,
    }

    return (
        train_structural,
        valid_structural,
        audit,
    )


# ============================================================
# 7. FEATURE FUSION
# ============================================================

def assemble_features(
    families,
    arrays,
    indices,
    structural_features,
):
    """
    Assemble candidate features in their original family order.

    Structural features are supplied from fold-specific PCA.
    """

    parts = []

    for family in families:

        if family == "STRUCTURAL":

            part = structural_features

        else:

            part = arrays[family][indices]

        parts.append(part)

    fused = np.concatenate(
        parts,
        axis=1,
    )

    if not np.isfinite(fused).all():
        raise ValueError(
            "Non-finite fused features."
        )

    return fused


# ============================================================
# 8. CLASSIFIER
# ============================================================

def create_model(C, gamma):
    """Create the original SVM classification pipeline."""

    return Pipeline([
        (
            "scaler",
            StandardScaler(),
        ),
        (
            "classifier",
            SVC(
                kernel="rbf",
                C=C,
                gamma=gamma,
                class_weight="balanced",
            ),
        ),
    ])


# ============================================================
# 9. METRIC CALCULATION
# ============================================================

def calculate_metrics(y_true, y_pred):

    return {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "precision_macro": precision_score(
            y_true,
            y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),

        "recall_macro": recall_score(
            y_true,
            y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),

        "weighted_f1": f1_score(
            y_true,
            y_pred,
            labels=CLASSES,
            average="weighted",
            zero_division=0,
        ),
    }


# ============================================================
# 10. CLASS-LEVEL METRICS
# ============================================================

def get_class_metrics(
    y_true,
    y_pred,
    candidate,
    method,
    fold=None,
):
    """Calculate per-class precision, recall and F1."""

    report = classification_report(
        y_true,
        y_pred,
        labels=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    records = []

    for class_name in CLASSES:

        records.append({
            "candidate": candidate,
            "method": method,
            "fold": fold,
            "class_name": class_name,
            "precision": report[class_name]["precision"],
            "recall": report[class_name]["recall"],
            "f1_score": report[class_name]["f1-score"],
            "support": report[class_name]["support"],
        })

    return records


# ============================================================
# 11. MAIN NESTED CROSS-VALIDATION
# ============================================================

def run_experiments(
    folds,
    arrays,
    raw_hog,
    raw_retained,
    pca_parameters,
):

    y = folds["class_name"].to_numpy()

    outer_assignment = (
        folds["validation_fold"].to_numpy()
    )

    sample_ids = folds["sample_id"].to_numpy()

    # Store complete out-of-fold predictions.
    predictions = {}

    for candidate in CANDIDATES:

        for method in ["FIXED", "TUNED"]:

            predictions[(candidate, method)] = (
                np.full(len(y), None, dtype=object)
            )

    predictions[
        ("NESTED_SELECTION", "NESTED_SELECTED")
    ] = np.full(len(y), None, dtype=object)

    fold_records = []
    fold_class_records = []

    parameter_records = []
    selection_records = []
    pca_audit_records = []

    total_start = time.perf_counter()

    print("\n========== EXP-L3-R STARTED ==========")

    # --------------------------------------------------------
    # OUTER CROSS-VALIDATION
    # --------------------------------------------------------

    for outer_fold in range(
        1,
        OUTER_FOLDS + 1,
    ):

        print("\n" + "=" * 70)
        print("OUTER FOLD:", outer_fold)
        print("=" * 70)

        train_indices = np.where(
            outer_assignment != outer_fold
        )[0]

        valid_indices = np.where(
            outer_assignment == outer_fold
        )[0]

        y_train = y[train_indices]
        y_valid = y[valid_indices]

        print("Outer training samples:", len(train_indices))
        print("Outer validation samples:", len(valid_indices))

        # ----------------------------------------------------
        # A. Fit outer PCA using outer training only.
        # ----------------------------------------------------

        (
            outer_struct_train,
            outer_struct_valid,
            outer_audit,
        ) = fit_fold_pca(
            train_indices,
            valid_indices,
            raw_hog,
            raw_retained,
            pca_parameters,
        )

        pca_audit_records.append({
            "scope": "OUTER",
            "outer_fold": outer_fold,
            "inner_fold": None,
            **outer_audit,
        })

        print(
            "Outer PCA explained variance:",
            round(outer_audit["explained_variance"], 6),
        )

        # ----------------------------------------------------
        # B. Precompute inner fold-specific PCA.
        #
        # These transformations are shared across feature
        # configurations because structural PCA is identical.
        # ----------------------------------------------------

        inner_cv = StratifiedKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=SEED,
        )

        inner_cache = []

        inner_splits = inner_cv.split(
            np.zeros(len(train_indices)),
            y_train,
        )

        for inner_fold, (
            inner_train_local,
            inner_valid_local,
        ) in enumerate(
            inner_splits,
            start=1,
        ):

            inner_train_indices = (
                train_indices[inner_train_local]
            )

            inner_valid_indices = (
                train_indices[inner_valid_local]
            )

            (
                inner_struct_train,
                inner_struct_valid,
                inner_audit,
            ) = fit_fold_pca(
                inner_train_indices,
                inner_valid_indices,
                raw_hog,
                raw_retained,
                pca_parameters,
            )

            pca_audit_records.append({
                "scope": "INNER",
                "outer_fold": outer_fold,
                "inner_fold": inner_fold,
                **inner_audit,
            })

            inner_cache.append({
                "fold": inner_fold,
                "train_indices": inner_train_indices,
                "valid_indices": inner_valid_indices,
                "struct_train": inner_struct_train,
                "struct_valid": inner_struct_valid,
                "y_train": y[inner_train_indices],
                "y_valid": y[inner_valid_indices],
            })

        # ----------------------------------------------------
        # C. Optimize every feature configuration.
        # ----------------------------------------------------

        candidate_best = {}

        outer_candidate_features = {}

        for candidate, families in CANDIDATES.items():

            print("\n" + "-" * 65)
            print(candidate, "|", " + ".join(families))

            X_outer_train = assemble_features(
                families,
                arrays,
                train_indices,
                outer_struct_train,
            )

            X_outer_valid = assemble_features(
                families,
                arrays,
                valid_indices,
                outer_struct_valid,
            )

            expected_dimensions = sum(
                EXPECTED_DIMENSIONS[name]
                for name in families
            )

            if X_outer_train.shape[1] != expected_dimensions:
                raise ValueError(
                    f"{candidate}: Incorrect training dimensions."
                )

            outer_candidate_features[candidate] = (
                X_outer_train,
                X_outer_valid,
            )

            parameter_results = []

            # -----------------------------------------------
            # Inner hyperparameter search.
            # -----------------------------------------------

            for C, gamma in PARAMETER_GRID:

                inner_scores = []

                for inner in inner_cache:

                    X_inner_train = assemble_features(
                        families,
                        arrays,
                        inner["train_indices"],
                        inner["struct_train"],
                    )

                    X_inner_valid = assemble_features(
                        families,
                        arrays,
                        inner["valid_indices"],
                        inner["struct_valid"],
                    )

                    model = create_model(
                        C,
                        gamma,
                    )

                    # Scaling is fitted only on inner training.
                    model.fit(
                        X_inner_train,
                        inner["y_train"],
                    )

                    inner_predictions = model.predict(
                        X_inner_valid
                    )

                    score = f1_score(
                        inner["y_valid"],
                        inner_predictions,
                        labels=CLASSES,
                        average="macro",
                        zero_division=0,
                    )

                    inner_scores.append(float(score))

                mean_score = float(
                    np.mean(inner_scores)
                )

                result = {
                    "candidate": candidate,
                    "C": C,
                    "gamma": gamma,
                    "mean_inner_macro_f1": mean_score,
                    "inner_fold_scores": inner_scores,
                }

                parameter_results.append(result)

                parameter_records.append({
                    "outer_fold": outer_fold,
                    "candidate": candidate,
                    "C": C,
                    "gamma": str(gamma),
                    "mean_inner_macro_f1": mean_score,
                    "inner_fold_1_macro_f1": inner_scores[0],
                    "inner_fold_2_macro_f1": inner_scores[1],
                    "inner_fold_3_macro_f1": inner_scores[2],
                    "inner_fold_4_macro_f1": inner_scores[3],
                })

            # Stable tie-breaking: preserve grid order.
            best_result = max(
                parameter_results,
                key=lambda item: item["mean_inner_macro_f1"],
            )

            candidate_best[candidate] = best_result

            print(
                "Best inner Macro-F1:",
                round(
                    best_result["mean_inner_macro_f1"],
                    4,
                ),
            )

            print(
                "Best parameters:",
                {
                    "C": best_result["C"],
                    "gamma": best_result["gamma"],
                },
            )

        # ----------------------------------------------------
        # D. Select feature configuration within inner CV.
        # ----------------------------------------------------

        selected_candidate = max(
            CANDIDATES.keys(),
            key=lambda name: (
                candidate_best[name]["mean_inner_macro_f1"]
            ),
        )

        selected_parameters = candidate_best[
            selected_candidate
        ]

        print("\nSELECTED FEATURE CONFIGURATION:")
        print(selected_candidate)

        print(
            "Selected inner Macro-F1:",
            round(
                selected_parameters["mean_inner_macro_f1"],
                4,
            ),
        )

        print(
            "Selected parameters:",
            {
                "C": selected_parameters["C"],
                "gamma": selected_parameters["gamma"],
            },
        )

        selection_records.append({
            "outer_fold": outer_fold,
            "selected_candidate": selected_candidate,
            "families": " + ".join(
                CANDIDATES[selected_candidate]
            ),
            "feature_count": sum(
                EXPECTED_DIMENSIONS[name]
                for name in CANDIDATES[selected_candidate]
            ),
            "C": selected_parameters["C"],
            "gamma": str(selected_parameters["gamma"]),
            "inner_macro_f1": (
                selected_parameters["mean_inner_macro_f1"]
            ),
        })

        # ----------------------------------------------------
        # E. Fit outer models and predict outer validation.
        # ----------------------------------------------------

        tuned_outer_predictions = {}

        for candidate, families in CANDIDATES.items():

            X_outer_train, X_outer_valid = (
                outer_candidate_features[candidate]
            )

            best_parameters = candidate_best[candidate]

            # Fixed original baseline.
            fixed_model = create_model(
                FIXED_PARAMETERS["C"],
                FIXED_PARAMETERS["gamma"],
            )

            fixed_start = time.perf_counter()

            fixed_model.fit(
                X_outer_train,
                y_train,
            )

            fixed_predictions = fixed_model.predict(
                X_outer_valid
            )

            fixed_time = (
                time.perf_counter() - fixed_start
            )

            # Inner-optimized SVM.
            tuned_model = create_model(
                best_parameters["C"],
                best_parameters["gamma"],
            )

            tuned_start = time.perf_counter()

            tuned_model.fit(
                X_outer_train,
                y_train,
            )

            tuned_predictions = tuned_model.predict(
                X_outer_valid
            )

            tuned_time = (
                time.perf_counter() - tuned_start
            )

            tuned_outer_predictions[candidate] = (
                tuned_predictions
            )

            # Store complete OOF predictions.
            predictions[
                (candidate, "FIXED")
            ][valid_indices] = fixed_predictions

            predictions[
                (candidate, "TUNED")
            ][valid_indices] = tuned_predictions

            # Fold metrics.
            for method, pred, fit_time in [
                ("FIXED", fixed_predictions, fixed_time),
                ("TUNED", tuned_predictions, tuned_time),
            ]:

                metrics = calculate_metrics(
                    y_valid,
                    pred,
                )

                fold_records.append({
                    "candidate": candidate,
                    "method": method,
                    "fold": outer_fold,
                    "feature_count": X_outer_train.shape[1],
                    **metrics,
                    "fit_time_seconds": fit_time,
                })

                fold_class_records.extend(
                    get_class_metrics(
                        y_valid,
                        pred,
                        candidate,
                        method,
                        outer_fold,
                    )
                )

                print(
                    f"{candidate} | {method} | "
                    f"Macro-F1={metrics['macro_f1']:.4f}"
                )

        # ----------------------------------------------------
        # F. Nested-selected outer prediction.
        #
        # Reuse the tuned model prediction for the feature
        # configuration selected entirely within inner CV.
        # ----------------------------------------------------

        selected_predictions = tuned_outer_predictions[
            selected_candidate
        ]

        predictions[
            ("NESTED_SELECTION", "NESTED_SELECTED")
        ][valid_indices] = selected_predictions

        selected_metrics = calculate_metrics(
            y_valid,
            selected_predictions,
        )

        fold_records.append({
            "candidate": "NESTED_SELECTION",
            "method": "NESTED_SELECTED",
            "fold": outer_fold,
            "feature_count": sum(
                EXPECTED_DIMENSIONS[name]
                for name in CANDIDATES[selected_candidate]
            ),
            **selected_metrics,
            "fit_time_seconds": None,
        })

        fold_class_records.extend(
            get_class_metrics(
                y_valid,
                selected_predictions,
                "NESTED_SELECTION",
                "NESTED_SELECTED",
                outer_fold,
            )
        )

        print(
            "NESTED SELECTION Macro-F1:",
            round(
                selected_metrics["macro_f1"],
                4,
            ),
        )

    # --------------------------------------------------------
    # Verify complete OOF coverage.
    # --------------------------------------------------------

    for key, values in predictions.items():

        if any(value is None for value in values):
            raise ValueError(
                f"Incomplete OOF predictions: {key}"
            )

    elapsed = time.perf_counter() - total_start

    print("\nTotal experiment time:", round(elapsed, 2), "seconds")

    return {
        "predictions": predictions,
        "fold_records": fold_records,
        "fold_class_records": fold_class_records,
        "parameter_records": parameter_records,
        "selection_records": selection_records,
        "pca_audit_records": pca_audit_records,
        "elapsed_seconds": elapsed,
        "sample_ids": sample_ids,
        "y": y,
    }


# ============================================================
# 12. AGGREGATE POOLED OOF RESULTS
# ============================================================

def aggregate_results(results):

    y = results["y"]

    predictions = results["predictions"]

    fold_df = pd.DataFrame(
        results["fold_records"]
    )

    summary_records = []
    pooled_class_records = []
    confusion_records = []
    wide_confusion_records = []

    prediction_frames = []

    for (candidate, method), predicted in predictions.items():

        metrics = calculate_metrics(
            y,
            predicted,
        )

        subset = fold_df[
            (fold_df["candidate"] == candidate)
            & (fold_df["method"] == method)
        ]

        summary_records.append({
            "candidate": candidate,
            "method": method,
            "feature_count": (
                subset["feature_count"].iloc[0]
                if subset["feature_count"].nunique() == 1
                else np.nan
            ),
            "pooled_accuracy": metrics["accuracy"],
            "pooled_precision_macro": metrics["precision_macro"],
            "pooled_recall_macro": metrics["recall_macro"],
            "pooled_macro_f1": metrics["macro_f1"],
            "pooled_weighted_f1": metrics["weighted_f1"],
            "mean_fold_macro_f1": subset["macro_f1"].mean(),
            "std_fold_macro_f1": subset["macro_f1"].std(ddof=1),
        })

        pooled_class_records.extend(
            get_class_metrics(
                y,
                predicted,
                candidate,
                method,
            )
        )

        matrix = confusion_matrix(
            y,
            predicted,
            labels=CLASSES,
        )

        for i, actual in enumerate(CLASSES):

            wide_row = {
                "candidate": candidate,
                "method": method,
                "actual_class": actual,
            }

            for j, predicted_class in enumerate(CLASSES):

                count = int(matrix[i, j])

                wide_row[predicted_class] = count

                confusion_records.append({
                    "candidate": candidate,
                    "method": method,
                    "actual_class": actual,
                    "predicted_class": predicted_class,
                    "count": count,
                })

            wide_confusion_records.append(wide_row)

        prediction_frames.append(
            pd.DataFrame({
                "sample_id": results["sample_ids"],
                "class_name": y,
                "candidate": candidate,
                "method": method,
                "predicted_class": predicted,
            })
        )

    summary = pd.DataFrame(summary_records)

    class_df = pd.DataFrame(
        pooled_class_records
    )

    confusion_df = pd.DataFrame(
        confusion_records
    )

    wide_confusion_df = pd.DataFrame(
        wide_confusion_records
    )

    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    return {
        "summary": summary,
        "fold_metrics": fold_df,
        "fold_class_metrics": pd.DataFrame(
            results["fold_class_records"]
        ),
        "class_metrics": class_df,
        "confusion": confusion_df,
        "wide_confusion": wide_confusion_df,
        "predictions": predictions_df,
    }


# ============================================================
# 13. SAVE EXPERIMENT RESULTS
# ============================================================

def save_results(results, aggregated):

    aggregated["summary"].to_csv(
        OUTPUT_DIR / "leakage_free_summary.csv",
        index=False,
    )

    aggregated["fold_metrics"].to_csv(
        OUTPUT_DIR / "leakage_free_fold_metrics.csv",
        index=False,
    )

    aggregated["fold_class_metrics"].to_csv(
        OUTPUT_DIR / "leakage_free_fold_class_metrics.csv",
        index=False,
    )

    aggregated["class_metrics"].to_csv(
        OUTPUT_DIR / "leakage_free_class_metrics.csv",
        index=False,
    )

    aggregated["confusion"].to_csv(
        OUTPUT_DIR / "leakage_free_confusion_matrices.csv",
        index=False,
    )

    aggregated["wide_confusion"].to_csv(
        OUTPUT_DIR / "leakage_free_confusion_matrices_wide.csv",
        index=False,
    )

    aggregated["predictions"].to_csv(
        OUTPUT_DIR / "leakage_free_oof_predictions.csv",
        index=False,
    )

    pd.DataFrame(
        results["parameter_records"]
    ).to_csv(
        OUTPUT_DIR / "inner_hyperparameter_search.csv",
        index=False,
    )

    pd.DataFrame(
        results["selection_records"]
    ).to_csv(
        OUTPUT_DIR / "outer_fold_selection.csv",
        index=False,
    )

    pd.DataFrame(
        results["pca_audit_records"]
    ).to_csv(
        OUTPUT_DIR / "pca_fold_audit.csv",
        index=False,
    )

    print("\n========== LEAKAGE-FREE OOF RESULTS ==========")

    print(
        aggregated["summary"]
        .sort_values(
            "pooled_macro_f1",
            ascending=False,
        )
        .to_string(index=False)
    )

    print("\n========== OUTER FOLD FEATURE SELECTION ==========")

    print(
        pd.DataFrame(
            results["selection_records"]
        ).to_string(index=False)
    )


# ============================================================
# 14. GENERATE RESEARCH VISUALIZATIONS
# ============================================================

def generate_graphs(aggregated):

    summary = aggregated["summary"]

    # --------------------------------------------------------
    # Figure 1: Fixed versus tuned SVM.
    # --------------------------------------------------------

    comparison = summary[
        summary["candidate"].isin(CANDIDATES)
    ]

    pivot = comparison.pivot(
        index="candidate",
        columns="method",
        values="pooled_macro_f1",
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    pivot.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title(
        "EXP-L3-R: Fixed versus Tuned SVM"
    )

    ax.set_xlabel("Feature Configuration")
    ax.set_ylabel("Pooled OOF Macro-F1")
    ax.set_ylim(0, 1)

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "fixed_vs_tuned_macro_f1.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Figure 2: Nested-selected class F1.
    # --------------------------------------------------------

    class_df = aggregated["class_metrics"]

    selected_classes = class_df[
        (class_df["candidate"] == "NESTED_SELECTION")
        & (class_df["method"] == "NESTED_SELECTED")
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        selected_classes["class_name"],
        selected_classes["f1_score"],
    )

    ax.set_title(
        "EXP-L3-R: Nested-Selected Class F1"
    )

    ax.set_xlabel("Aesthetic Category")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "nested_selected_class_f1.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Figure 3: Nested-selected confusion matrix.
    # --------------------------------------------------------

    confusion = aggregated["confusion"]

    matrix_df = confusion[
        (confusion["candidate"] == "NESTED_SELECTION")
        & (confusion["method"] == "NESTED_SELECTED")
    ]

    matrix = matrix_df.pivot(
        index="actual_class",
        columns="predicted_class",
        values="count",
    ).loc[CLASSES, CLASSES]

    fig, ax = plt.subplots(figsize=(8, 7))

    image = ax.imshow(
        matrix.to_numpy(),
        interpolation="nearest",
    )

    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))

    ax.set_xticklabels(
        CLASSES,
        rotation=35,
        ha="right",
    )

    ax.set_yticklabels(CLASSES)

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_title(
        "EXP-L3-R: Nested-Selected Confusion Matrix"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Sample Count",
    )

    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):

            ax.text(
                j,
                i,
                str(matrix.iloc[i, j]),
                ha="center",
                va="center",
            )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "nested_selected_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Figure 4: Feature configuration selection frequency.
    # --------------------------------------------------------

    selections = pd.read_csv(
        OUTPUT_DIR / "outer_fold_selection.csv"
    )

    counts = (
        selections["selected_candidate"]
        .value_counts()
        .reindex(CANDIDATES.keys(), fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        counts.index,
        counts.values,
    )

    ax.set_title(
        "EXP-L3-R: Inner-Selected Feature Configurations"
    )

    ax.set_xlabel("Feature Configuration")
    ax.set_ylabel("Number of Outer Folds Selected")

    ax.set_ylim(0, OUTER_FOLDS)

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "feature_selection_frequency.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Figure 5: Outer-fold Macro-F1 stability.
    # --------------------------------------------------------

    fold_df = aggregated["fold_metrics"]

    fold_df = fold_df[
        fold_df["candidate"].isin(CANDIDATES)
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    for candidate in CANDIDATES:

        for method in ["FIXED", "TUNED"]:

            subset = fold_df[
                (fold_df["candidate"] == candidate)
                & (fold_df["method"] == method)
            ].sort_values("fold")

            ax.plot(
                subset["fold"],
                subset["macro_f1"],
                marker="o",
                label=f"{candidate} - {method}",
            )

    ax.set_title(
        "EXP-L3-R: Outer-Fold Macro-F1 Stability"
    )

    ax.set_xlabel("Outer Fold")
    ax.set_ylabel("Macro-F1")

    ax.set_xticks(
        range(1, OUTER_FOLDS + 1)
    )

    ax.set_ylim(0, 1)

    ax.legend(
        fontsize=8,
        ncol=2,
    )

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "outer_fold_stability.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nResearch visualizations generated.")


# ============================================================
# 15. SAVE EXPERIMENT METADATA
# ============================================================

def save_metadata(
    folds,
    pca_parameters,
    results,
):

    metadata = {
        "experiment": "EXP-L3-R",

        "title": (
            "Leakage-Free Nested SVM Optimization"
        ),

        "training_samples": len(folds),

        "outer_folds": OUTER_FOLDS,

        "inner_folds": INNER_FOLDS,

        "random_state": SEED,

        "feature_configurations": CANDIDATES,

        "expected_dimensions": EXPECTED_DIMENSIONS,

        "pca_configuration": pca_parameters,

        "pca_method": (
            "Fit separately on each inner and outer "
            "training partition."
        ),

        "scaling_method": (
            "StandardScaler fitted within each "
            "training partition."
        ),

        "classifier": "SVC",

        "kernel": "rbf",

        "class_weight": "balanced",

        "optimization_metric": "Macro-F1",

        "parameter_grid": {
            "C": C_VALUES,
            "gamma": GAMMA_VALUES,
        },

        "fixed_baseline": FIXED_PARAMETERS,

        "independent_test_used": False,

        "original_fitted_pca_transformation_reused": False,

        "original_hog_features_reused": True,

        "feature_extraction_repeated": False,

        "outer_fold_feature_selection": True,

        "pca_fit_count": len(
            results["pca_audit_records"]
        ),

        "total_experiment_time_seconds": (
            results["elapsed_seconds"]
        ),
    }

    with (
        OUTPUT_DIR / "experiment_metadata.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )


# ============================================================
# 16. MAIN
# ============================================================

def main():

    print("\n========== EXP-L3-R INITIALIZATION ==========")

    folds = load_folds()

    arrays = load_regular_features(folds)

    (
        raw_hog,
        raw_retained,
        pca_parameters,
    ) = load_raw_structural_features(folds)

    print("\nAll original feature families verified.")

    results = run_experiments(
        folds,
        arrays,
        raw_hog,
        raw_retained,
        pca_parameters,
    )

    aggregated = aggregate_results(results)

    save_results(
        results,
        aggregated,
    )

    generate_graphs(aggregated)

    save_metadata(
        folds,
        pca_parameters,
        results,
    )

    print("\n========== EXP-L3-R COMPLETED ==========")

    print("Training samples:", len(folds))

    print(
        "PCA fold-specific fits:",
        len(results["pca_audit_records"]),
    )

    print(
        "Independent test used: NO"
    )

    print(
        "Output directory:",
        OUTPUT_DIR,
    )

    print(
        "Figure directory:",
        FIGURE_DIR,
    )


if __name__ == "__main__":
    main()
