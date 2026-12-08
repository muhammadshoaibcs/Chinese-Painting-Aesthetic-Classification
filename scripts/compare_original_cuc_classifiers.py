
"""
Chinese Painting Aesthetic Classification

Controlled feature comparison and NDD ablation study.

EXP-A: Reconstructed fused baseline (435)
EXP-B: CUC-inspired core (95)
EXP-C: CUC-inspired core + NDD (120)
EXP-D: CUC-inspired core + NDD-PCA-1 (96)
EXP-E: CUC-inspired core + NDD-PCA-3 (98)

Protocol:
    - 395 training paintings
    - 8 classifier configurations
    - Stratified 5-fold cross-validation
    - Fold-specific PCA
    - Random seed 42
    - Macro-F1 model selection

Independent test data is not accessed.
"""

from pathlib import Path
import sys
import json
import time
import warnings

import numpy as np
import pandas as pd
import sklearn

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Reuse the original experimental configurations.
from scripts.train_classical_classifiers import (
    build_classifiers,
    calculate_metrics,
)

RANDOM_SEED = 42
N_SPLITS = 5
EXPECTED_SAMPLES = 395

FEATURE_DIR = PROJECT_ROOT / "outputs/features"

BASELINE_PATH = (
    FEATURE_DIR / "fused/train_fused_features.csv"
)

STRUCTURAL_PATH = (
    FEATURE_DIR / "structural/train_structural_features.csv"
)

CUC_PATH = (
    FEATURE_DIR
    / "original_cuc/train_original_cuc_features.csv"
)

CORE_PATH = (
    FEATURE_DIR
    / "original_cuc/train_original_cuc_95_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/metrics/original_cuc_comparison"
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

EXPECTED_CLASS_COUNTS = {
    "Desolate": 34,
    "Elegant": 82,
    "Majestic": 89,
    "Tranquil": 42,
    "Vibrant": 148,
}

NDD_COLUMNS = [
    f"N{i:02d}" for i in range(1, 26)
]

EXPERIMENTS = {
    "EXP_A_BASELINE_435": 435,
    "EXP_B_CORE_95": 95,
    "EXP_C_FULL_120": 120,
    "EXP_D_NDD_PCA_1": 96,
    "EXP_E_NDD_PCA_3": 98,
}


# ============================================================
# 2. DATA VALIDATION
# ============================================================

def validate_metadata(df, name, reference=None):
    """Validate training metadata and sample alignment."""

    if len(df) != EXPECTED_SAMPLES:
        raise ValueError(f"{name}: incorrect sample count.")

    if df[METADATA_COLUMNS].isna().any().any():
        raise ValueError(f"{name}: missing metadata.")

    if not df["sample_id"].is_unique:
        raise ValueError(f"{name}: duplicate sample IDs.")

    if not df["original_sha256"].is_unique:
        raise ValueError(f"{name}: duplicate image hashes.")

    if not df["split"].eq("train").all():
        raise ValueError(f"{name}: non-training samples.")

    if (
        df["class_name"].value_counts().to_dict()
        != EXPECTED_CLASS_COUNTS
    ):
        raise ValueError(f"{name}: class distribution mismatch.")

    if reference is not None:

        for column in METADATA_COLUMNS:

            if not np.array_equal(
                df[column].to_numpy(),
                reference[column].to_numpy(),
            ):
                raise ValueError(
                    f"{name}: {column} alignment failed."
                )

    print(f"{name}: metadata validation PASSED")


def numerical_matrix(df, columns, expected_count, name):
    """Convert validated numerical columns into a matrix."""

    if len(columns) != expected_count:
        raise ValueError(
            f"{name}: expected {expected_count} columns, "
            f"found {len(columns)}."
        )

    matrix = df[columns].to_numpy(dtype=np.float64)

    if not np.isfinite(matrix).all():
        raise ValueError(f"{name}: non-finite values.")

    print(f"{name}: {matrix.shape}")

    return matrix


# ============================================================
# 3. LOAD TRAINING FEATURE MATRICES
# ============================================================

def load_training_data():
    """Load only the frozen training feature artifacts."""

    print("\n========== LOADING TRAINING DATA ==========")

    baseline = pd.read_csv(BASELINE_PATH)
    structural = pd.read_csv(STRUCTURAL_PATH)
    cuc = pd.read_csv(CUC_PATH)
    core = pd.read_csv(CORE_PATH)

    validate_metadata(baseline, "Baseline")

    validate_metadata(
        structural, "Raw structural", baseline
    )

    validate_metadata(
        cuc, "CUC full", baseline
    )

    validate_metadata(
        core, "CUC core", baseline
    )

    # Identify all baseline numerical descriptors.
    baseline_columns = [
        column for column in baseline.columns
        if column not in METADATA_COLUMNS
    ]

    if len(baseline_columns) != 435:
        raise ValueError("Incorrect baseline dimensions.")

    # Remove previously fitted PCA components.
    old_pca_columns = [
        column for column in baseline_columns
        if column.startswith("pca_component_")
    ]

    expected_pca_columns = [
        f"pca_component_{i:03d}"
        for i in range(1, 101)
    ]

    if old_pca_columns != expected_pca_columns:
        raise ValueError("Unexpected baseline PCA schema.")

    # Preserve the other 335 baseline descriptors.
    fixed_columns = [
        column for column in baseline_columns
        if column not in old_pca_columns
    ]

    if "extraction_time_ms" in fixed_columns:
        raise ValueError("Timing metadata in baseline.")

    # Extract the raw HOG features.
    hog_columns = [
        column for column in structural.columns
        if column.startswith("hog_")
    ]

    # Confirm that all 14 edge and gradient descriptors
    # were preserved in the original fused baseline.
    preserved_columns = [
        column for column in structural.columns
        if column not in METADATA_COLUMNS
        and column != "extraction_time_ms"
        and not column.startswith("hog_")
    ]

    if len(preserved_columns) != 14:
        raise ValueError("Structural descriptor mismatch.")

    if not set(preserved_columns).issubset(fixed_columns):
        raise ValueError("Missing structural descriptors.")

    np.testing.assert_allclose(
        baseline[preserved_columns].to_numpy(dtype=float),
        structural[preserved_columns].to_numpy(dtype=float),
        rtol=1e-8,
        atol=1e-9,
    )

    # Identify the 95 core CUC-inspired descriptors.
    core_columns = [
        column for column in core.columns
        if column not in METADATA_COLUMNS
    ]

    full_columns = [
        column for column in cuc.columns
        if column not in METADATA_COLUMNS
    ]

    if full_columns != core_columns + NDD_COLUMNS:
        raise ValueError("CUC feature schema mismatch.")

    # Verify the core descriptors are identical in both files.
    np.testing.assert_allclose(
        core[core_columns].to_numpy(dtype=float),
        cuc[core_columns].to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-12,
    )

    X_fixed = numerical_matrix(
        baseline, fixed_columns, 335,
        "Fixed baseline descriptors"
    )

    X_hog = numerical_matrix(
        structural, hog_columns, 34596,
        "Raw HOG descriptors"
    )

    X_core = numerical_matrix(
        core, core_columns, 95,
        "CUC core descriptors"
    )

    X_ndd = numerical_matrix(
        cuc, NDD_COLUMNS, 25,
        "NDD descriptors"
    )

    if not ((X_ndd >= 0) & (X_ndd <= 1)).all():
        raise ValueError("Invalid NDD range.")

    y = baseline["class_name"].to_numpy()

    metadata = baseline[METADATA_COLUMNS].copy()

    # Preserve the original baseline feature order.
    baseline_layout = {
        "all_columns": baseline_columns,
        "fixed_columns": fixed_columns,
        "pca_columns": old_pca_columns,
    }

    return (
        metadata,
        X_fixed,
        X_hog,
        X_core,
        X_ndd,
        y,
        baseline_layout,
    )


# ============================================================
# 4. RECONSTRUCT BASELINE FEATURE ORDER
# ============================================================

def assemble_baseline(fixed, reduced, layout):
    """Insert newly fitted PCA components in original order."""

    fixed_df = pd.DataFrame(
        fixed,
        columns=layout["fixed_columns"],
    )

    pca_df = pd.DataFrame(
        reduced,
        columns=layout["pca_columns"],
    )

    combined = pd.concat(
        [fixed_df, pca_df],
        axis=1,
    )

    return combined[
        layout["all_columns"]
    ].to_numpy(dtype=np.float64)


# ============================================================
# 5. BUILD FOLD-SPECIFIC FEATURE REPRESENTATIONS
# ============================================================

def build_fold_features(
    train_idx,
    val_idx,
    X_fixed,
    X_hog,
    X_core,
    X_ndd,
    layout,
):
    """Fit dimensionality reduction using training data only."""

    start_time = time.perf_counter()

    # --------------------------------------------------------
    # A. Reconstruct the original HOG PCA representation.
    # --------------------------------------------------------

    hog_pca = PCA(
        n_components=100,
        svd_solver="randomized",
        random_state=RANDOM_SEED,
        n_oversamples=10,
        iterated_power=3,
        whiten=False,
    )

    hog_pca.fit(X_hog[train_idx])

    hog_train = hog_pca.transform(X_hog[train_idx])
    hog_val = hog_pca.transform(X_hog[val_idx])

    baseline_train = assemble_baseline(
        X_fixed[train_idx],
        hog_train,
        layout,
    )

    baseline_val = assemble_baseline(
        X_fixed[val_idx],
        hog_val,
        layout,
    )

    # --------------------------------------------------------
    # B. Original 95-dimensional core representation.
    # --------------------------------------------------------

    core_train = X_core[train_idx]
    core_val = X_core[val_idx]

    # --------------------------------------------------------
    # C. Full 120-dimensional representation.
    # --------------------------------------------------------

    full_train = np.hstack([
        core_train,
        X_ndd[train_idx],
    ])

    full_val = np.hstack([
        core_val,
        X_ndd[val_idx],
    ])

    # --------------------------------------------------------
    # D/E. Standardize and reduce NDD within this fold.
    # --------------------------------------------------------

    ndd_scaler = StandardScaler()

    ndd_train_scaled = ndd_scaler.fit_transform(
        X_ndd[train_idx]
    )

    ndd_val_scaled = ndd_scaler.transform(
        X_ndd[val_idx]
    )

    # Fit three components once and reuse the first
    # component for the PCA-1 experiment.
    ndd_pca = PCA(
        n_components=3,
        svd_solver="full",
        whiten=False,
    )

    ndd_train = ndd_pca.fit_transform(
        ndd_train_scaled
    )

    ndd_val = ndd_pca.transform(
        ndd_val_scaled
    )

    pca1_train = np.hstack([
        core_train,
        ndd_train[:, :1],
    ])

    pca1_val = np.hstack([
        core_val,
        ndd_val[:, :1],
    ])

    pca3_train = np.hstack([
        core_train,
        ndd_train,
    ])

    pca3_val = np.hstack([
        core_val,
        ndd_val,
    ])

    representations = {
        "EXP_A_BASELINE_435": (
            baseline_train, baseline_val
        ),

        "EXP_B_CORE_95": (
            core_train, core_val
        ),

        "EXP_C_FULL_120": (
            full_train, full_val
        ),

        "EXP_D_NDD_PCA_1": (
            pca1_train, pca1_val
        ),

        "EXP_E_NDD_PCA_3": (
            pca3_train, pca3_val
        ),
    }

    # Validate every representation.
    for name, (X_train, X_val) in representations.items():

        dimensions = EXPERIMENTS[name]

        if X_train.shape != (len(train_idx), dimensions):
            raise ValueError(f"{name}: training shape mismatch.")

        if X_val.shape != (len(val_idx), dimensions):
            raise ValueError(f"{name}: validation shape mismatch.")

        if not np.isfinite(X_train).all():
            raise ValueError(f"{name}: invalid training values.")

        if not np.isfinite(X_val).all():
            raise ValueError(f"{name}: invalid validation values.")

    diagnostics = {
        "hog_pca_variance": float(
            hog_pca.explained_variance_ratio_.sum()
        ),

        "ndd_pc1_variance": float(
            ndd_pca.explained_variance_ratio_[0]
        ),

        "ndd_pc3_cumulative_variance": float(
            ndd_pca.explained_variance_ratio_.sum()
        ),

        "preprocessing_time_seconds": (
            time.perf_counter() - start_time
        ),
    }

    return representations, diagnostics


# ============================================================
# 6. CONTROLLED CROSS-VALIDATION
# ============================================================

def run_comparison(
    metadata,
    X_fixed,
    X_hog,
    X_core,
    X_ndd,
    y,
    layout,
):
    """Evaluate every representation on identical CV folds."""

    classifiers = build_classifiers()

    if len(classifiers) != 8:
        raise ValueError("Expected eight classifiers.")

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    folds = list(cv.split(X_core, y))

    fold_results = []
    pca_diagnostics = []

    fold_assignments = np.zeros(
        len(y), dtype=int
    )

    oof_predictions = {
        (experiment, model): np.full(
            len(y), None, dtype=object
        )
        for experiment in EXPERIMENTS
        for model in classifiers
    }

    total_fits = (
        len(EXPERIMENTS)
        * len(classifiers)
        * N_SPLITS
    )

    completed_fits = 0

    print("\n========== EXPERIMENT CONFIGURATION ==========")
    print("Representations:", len(EXPERIMENTS))
    print("Classifiers:", len(classifiers))
    print("Cross-validation folds:", N_SPLITS)
    print("Total classifier fits:", total_fits)

    # Process one fold at a time to avoid repeatedly
    # fitting the expensive structural PCA.
    for fold_number, (train_idx, val_idx) in enumerate(
        folds, start=1
    ):

        print("\n" + "=" * 70)
        print(f"FOLD {fold_number}/{N_SPLITS}")
        print("=" * 70)

        if np.intersect1d(train_idx, val_idx).size:
            raise ValueError("Fold overlap detected.")

        if np.any(fold_assignments[val_idx] != 0):
            raise ValueError("Repeated validation assignment.")

        fold_assignments[val_idx] = fold_number

        y_train = y[train_idx]
        y_val = y[val_idx]

        print("Training samples:", len(train_idx))
        print("Validation samples:", len(val_idx))
        print("Fitting fold-specific PCA...")

        representations, diagnostics = build_fold_features(
            train_idx,
            val_idx,
            X_fixed,
            X_hog,
            X_core,
            X_ndd,
            layout,
        )

        pca_diagnostics.append({
            "fold": fold_number,
            **diagnostics,
        })

        print(
            "HOG PCA explained variance:",
            f"{diagnostics['hog_pca_variance']:.4f}"
        )

        print(
            "NDD PCA-1 explained variance:",
            f"{diagnostics['ndd_pc1_variance']:.4f}"
        )

        print(
            "NDD PCA-3 explained variance:",
            f"{diagnostics['ndd_pc3_cumulative_variance']:.4f}"
        )

        for experiment, (X_train, X_val) in (
            representations.items()
        ):

            print("\nEXPERIMENT:", experiment)

            for model_name, model in classifiers.items():

                start_time = time.perf_counter()

                # Clone the original classifier configuration.
                fold_model = clone(model)

                with warnings.catch_warnings(record=True) as caught:

                    warnings.simplefilter("always")

                    fold_model.fit(X_train, y_train)

                predictions = fold_model.predict(X_val)

                elapsed = time.perf_counter() - start_time

                key = (experiment, model_name)

                oof_predictions[key][val_idx] = predictions

                metrics = calculate_metrics(
                    y_val,
                    predictions,
                )

                fold_results.append({
                    "experiment": experiment,
                    "features": EXPERIMENTS[experiment],
                    "model": model_name,
                    "fold": fold_number,
                    **metrics,
                    "fit_predict_seconds": elapsed,
                    "warning_count": len(caught),
                })

                completed_fits += 1

                print(
                    f"[{completed_fits}/{total_fits}] "
                    f"{model_name} | "
                    f"Accuracy={metrics['accuracy']:.4f} | "
                    f"Macro-F1={metrics['f1_macro']:.4f}"
                )

                for warning_item in caught:
                    print("WARNING:", warning_item.message)

    if not np.all(fold_assignments > 0):
        raise ValueError("Missing validation assignments.")

    if completed_fits != total_fits:
        raise ValueError("Incomplete classification experiment.")

    return (
        fold_results,
        pca_diagnostics,
        fold_assignments,
        oof_predictions,
    )


# ============================================================
# 7. SAVE DETAILED EXPERIMENT RESULTS
# ============================================================

def save_results(
    metadata,
    y,
    fold_results,
    pca_diagnostics,
    fold_assignments,
    oof_predictions,
    elapsed,
):
    """Save metrics, predictions and reproducibility metadata."""

    fold_df = pd.DataFrame(fold_results)

    fold_df.to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False,
    )

    pd.DataFrame(pca_diagnostics).to_csv(
        OUTPUT_DIR / "fold_pca_diagnostics.csv",
        index=False,
    )

    # Save the exact validation fold for each sample.
    assignments = metadata.copy()

    assignments["validation_fold"] = fold_assignments

    assignments.to_csv(
        OUTPUT_DIR / "cv_fold_assignments.csv",
        index=False,
    )

    summaries = []
    class_records = []

    detail_dir = OUTPUT_DIR / "details"

    detail_dir.mkdir(parents=True, exist_ok=True)

    for (experiment, model), predictions in (
        oof_predictions.items()
    ):

        if pd.isna(predictions).any():
            raise ValueError(
                f"Missing predictions: {experiment}/{model}"
            )

        subset = fold_df[
            (fold_df["experiment"] == experiment)
            & (fold_df["model"] == model)
        ]

        if len(subset) != N_SPLITS:
            raise ValueError("Incomplete fold results.")

        pooled_metrics = calculate_metrics(
            y, predictions
        )

        summaries.append({
            "experiment": experiment,
            "features": EXPERIMENTS[experiment],
            "model": model,

            "accuracy_mean":
                subset["accuracy"].mean(),

            "accuracy_std":
                subset["accuracy"].std(ddof=1),

            "precision_macro_mean":
                subset["precision_macro"].mean(),

            "recall_macro_mean":
                subset["recall_macro"].mean(),

            "f1_macro_mean":
                subset["f1_macro"].mean(),

            "f1_macro_std":
                subset["f1_macro"].std(ddof=1),

            "f1_weighted_mean":
                subset["f1_weighted"].mean(),

            "pooled_oof_f1_macro":
                pooled_metrics["f1_macro"],

            "fit_predict_seconds":
                subset["fit_predict_seconds"].sum(),

            "warning_count":
                int(subset["warning_count"].sum()),
        })

        prefix = f"{experiment}__{model}"

        # Save sample-level out-of-fold predictions.
        prediction_df = assignments.copy()

        prediction_df["predicted_class"] = predictions

        prediction_df.to_csv(
            detail_dir / f"{prefix}_oof_predictions.csv",
            index=False,
        )

        # Save confusion matrix.
        matrix = confusion_matrix(
            y,
            predictions,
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
            detail_dir / f"{prefix}_confusion_matrix.csv"
        )

        # Save per-class evaluation.
        report = classification_report(
            y,
            predictions,
            labels=EXPECTED_CLASSES,
            output_dict=True,
            zero_division=0,
        )

        pd.DataFrame(report).transpose().to_csv(
            detail_dir / f"{prefix}_classification_report.csv"
        )

        for class_name in EXPECTED_CLASSES:

            class_records.append({
                "experiment": experiment,
                "model": model,
                "class_name": class_name,
                **report[class_name],
            })

    # Rank all 40 configurations.
    summary_df = pd.DataFrame(summaries)

    summary_df = summary_df.sort_values(
        ["f1_macro_mean", "accuracy_mean"],
        ascending=False,
    ).reset_index(drop=True)

    summary_df.insert(
        0,
        "rank",
        np.arange(1, len(summary_df) + 1),
    )

    summary_df.to_csv(
        OUTPUT_DIR / "comparison_summary.csv",
        index=False,
    )

    pd.DataFrame(class_records).to_csv(
        OUTPUT_DIR / "per_class_metrics.csv",
        index=False,
    )

    # Best classifier within each representation.
    best_df = summary_df.drop_duplicates(
        subset="experiment",
        keep="first",
    )

    best_df.to_csv(
        OUTPUT_DIR / "best_by_representation.csv",
        index=False,
    )

    # --------------------------------------------------------
    # NDD ablation: compare against the same classifier.
    # --------------------------------------------------------

    core_scores = (
        summary_df[
            summary_df["experiment"] == "EXP_B_CORE_95"
        ]
        .set_index("model")["f1_macro_mean"]
    )

    ablation_df = summary_df[
        summary_df["experiment"] != "EXP_A_BASELINE_435"
    ].copy()

    ablation_df["core_95_macro_f1"] = (
        ablation_df["model"].map(core_scores)
    )

    ablation_df["delta_vs_core_95"] = (
        ablation_df["f1_macro_mean"]
        - ablation_df["core_95_macro_f1"]
    )

    ablation_df.to_csv(
        OUTPUT_DIR / "ndd_ablation_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Reproducibility metadata.
    # --------------------------------------------------------

    experiment_metadata = {
        "experiment": "CUC-inspired feature comparison",
        "training_samples": EXPECTED_SAMPLES,
        "random_seed": RANDOM_SEED,
        "cross_validation": "StratifiedKFold",
        "folds": N_SPLITS,
        "feature_configurations": EXPERIMENTS,
        "classifiers": 8,
        "total_classifier_fits": len(fold_df),
        "selection_metric": "Mean CV Macro-F1",
        "structural_pca_fit_within_fold": True,
        "ndd_scaler_fit_within_fold": True,
        "ndd_pca_fit_within_fold": True,
        "independent_test_accessed": False,
        "hyperparameter_tuning_performed": False,
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "total_execution_seconds": elapsed,
    }

    with (
        OUTPUT_DIR / "experiment_metadata.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            experiment_metadata,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Display final comparison.
    # --------------------------------------------------------

    display_columns = [
        "rank",
        "experiment",
        "model",
        "accuracy_mean",
        "f1_macro_mean",
        "f1_macro_std",
        "f1_weighted_mean",
    ]

    print("\n========== TOP 10 CONFIGURATIONS ==========")

    print(
        summary_df[display_columns]
        .head(10)
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n========== BEST BY REPRESENTATION ==========")

    print(
        best_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n========== NDD ABLATION ==========")

    print(
        ablation_df[
            [
                "experiment",
                "model",
                "f1_macro_mean",
                "delta_vs_core_95",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nResults directory:", OUTPUT_DIR)


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    start_time = time.perf_counter()

    print("=" * 70)
    print("CUC-INSPIRED CONTROLLED CLASSIFICATION")
    print("=" * 70)

    (
        metadata,
        X_fixed,
        X_hog,
        X_core,
        X_ndd,
        y,
        layout,
    ) = load_training_data()

    (
        fold_results,
        pca_diagnostics,
        fold_assignments,
        oof_predictions,
    ) = run_comparison(
        metadata,
        X_fixed,
        X_hog,
        X_core,
        X_ndd,
        y,
        layout,
    )

    elapsed = time.perf_counter() - start_time

    save_results(
        metadata,
        y,
        fold_results,
        pca_diagnostics,
        fold_assignments,
        oof_predictions,
        elapsed,
    )

    print(f"\nExecution time: {elapsed:.2f} seconds")

    print("\nCONTROLLED COMPARISON COMPLETED.")


if __name__ == "__main__":
    main()
