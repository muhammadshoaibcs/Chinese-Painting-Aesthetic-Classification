
"""
F06: Recover and Verify the Training-Fitted PCA Transformer.

Purpose:
    Reconstruct the original F06 PCA transformer using the
    exact original training structural feature matrix.

Validation:
    1. Verify source matrix SHA256.
    2. Refit randomized PCA with original parameters.
    3. Compare reconstructed components against existing F06 output.
    4. Verify the serialized transformer.
    5. Save the transformer only after successful verification.

Important:
    - Never accesses independent test features.
    - Never modifies existing F06 feature files.
    - Does not overwrite the original PCA summary or schema.
"""

from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.decomposition import PCA


# =========================================================
# SECTION 01: PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATH = (
    PROJECT_ROOT
    / "outputs/features/structural/train_structural_features.csv"
)

REFERENCE_PATH = (
    PROJECT_ROOT
    / "outputs/features/structural_reduced/"
    / "train_structural_reduced_features.csv"
)

SCHEMA_PATH = (
    PROJECT_ROOT
    / "outputs/features/structural_reduced/"
    / "train_structural_reduced_feature_schema.json"
)

SUMMARY_PATH = (
    PROJECT_ROOT
    / "outputs/metrics/structural_pca_summary.json"
)

MODEL_DIRECTORY = (
    PROJECT_ROOT / "models/f06"
)

MODEL_PATH = (
    MODEL_DIRECTORY / "f06_hog_pca.joblib"
)

RECOVERY_REPORT = (
    MODEL_DIRECTORY / "f06_pca_recovery_report.json"
)

EXPECTED_SAMPLES = 395
EXPECTED_HOG_FEATURES = 34596
PCA_COMPONENTS = 100

RANDOM_STATE = 42
N_OVERSAMPLES = 10
ITERATED_POWER = 3

RTOL = 1e-8
ATOL = 1e-9

METADATA_COLUMNS = [
    "sample_id",
    "filename",
    "class_name",
    "split",
    "original_sha256",
    "extraction_time_ms",
]


# =========================================================
# SECTION 02: SHA256 UTILITY
# =========================================================

def calculate_sha256(file_path):
    """Calculate SHA256 fingerprint of a file."""

    digest = hashlib.sha256()

    with Path(file_path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# =========================================================
# SECTION 03: LOAD ORIGINAL CONFIGURATION
# =========================================================

def load_original_configuration():
    """Load and verify original F06 PCA configuration."""

    for path in [
        SOURCE_PATH,
        REFERENCE_PATH,
        SCHEMA_PATH,
        SUMMARY_PATH,
    ]:

        if not path.is_file():
            raise FileNotFoundError(path)

    with SCHEMA_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        schema = json.load(file)

    with SUMMARY_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    if schema["experiment"] != "F06":
        raise ValueError("Unexpected PCA schema.")

    if summary["experiment"] != "F06":
        raise ValueError("Unexpected PCA summary.")

    if schema["pca_components"] != PCA_COMPONENTS:
        raise ValueError("PCA component mismatch.")

    if schema["random_state"] != RANDOM_STATE:
        raise ValueError("Random state mismatch.")

    source_hash = calculate_sha256(SOURCE_PATH)

    if source_hash != schema["source_feature_matrix_sha256"]:
        raise ValueError(
            "Original training source SHA256 mismatch."
        )

    if source_hash != summary["source_matrix_sha256"]:
        raise ValueError(
            "Source hash does not match original PCA summary."
        )

    reference_hash = calculate_sha256(REFERENCE_PATH)

    if reference_hash != summary["feature_matrix_sha256"]:
        raise ValueError(
            "Original reduced feature matrix SHA256 mismatch."
        )

    print("Original F06 configuration verified.")
    print("Source SHA256:", source_hash)
    print("Reference SHA256:", reference_hash)

    return schema, summary, source_hash


# =========================================================
# SECTION 04: LOAD AND VALIDATE TRAINING MATRIX
# =========================================================

def load_training_matrix():
    """Load original training HOG descriptors."""

    dataframe = pd.read_csv(
        SOURCE_PATH,
        dtype={"sample_id": str}
    )

    if len(dataframe) != EXPECTED_SAMPLES:
        raise ValueError("Unexpected training sample count.")

    if dataframe["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs.")

    if not dataframe["split"].eq("train").all():
        raise ValueError("Non-training samples detected.")

    hog_columns = [
        column
        for column in dataframe.columns
        if column.startswith("hog_")
    ]

    if len(hog_columns) != EXPECTED_HOG_FEATURES:
        raise ValueError("Unexpected HOG dimensions.")

    hog_matrix = dataframe[
        hog_columns
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(hog_matrix).all():
        raise ValueError("Invalid HOG numerical values.")

    print("\nTraining matrix:", hog_matrix.shape)

    return dataframe, hog_columns, hog_matrix


# =========================================================
# SECTION 05: RECONSTRUCT ORIGINAL PCA
# =========================================================

def reconstruct_pca(hog_matrix):
    """Refit PCA using the exact original parameters."""

    print("\nReconstructing original PCA...")

    pca = PCA(
        n_components=PCA_COMPONENTS,
        svd_solver="randomized",
        random_state=RANDOM_STATE,
        n_oversamples=N_OVERSAMPLES,
        iterated_power=ITERATED_POWER,
    )

    reconstructed = pca.fit_transform(
        hog_matrix
    )

    if reconstructed.shape != (
        EXPECTED_SAMPLES,
        PCA_COMPONENTS
    ):
        raise ValueError("Unexpected PCA output dimensions.")

    if not np.isfinite(reconstructed).all():
        raise ValueError("Invalid reconstructed PCA values.")

    explained_variance = float(
        pca.explained_variance_ratio_.sum()
    )

    print("Reconstructed PCA:", reconstructed.shape)

    print(
        "Explained variance:",
        f"{explained_variance:.8f}"
    )

    return pca, reconstructed, explained_variance


# =========================================================
# SECTION 06: COMPARE AGAINST ORIGINAL F06 RESULTS
# =========================================================

def compare_original_results(
    dataframe,
    hog_matrix,
    pca,
    reconstructed,
):
    """Verify reconstructed PCA against saved training output."""

    reference = pd.read_csv(
        REFERENCE_PATH,
        dtype={"sample_id": str}
    )

    if dataframe["sample_id"].tolist() != (
        reference["sample_id"].tolist()
    ):
        raise ValueError("Sample ordering mismatch.")

    pca_columns = [
        f"pca_component_{index:03d}"
        for index in range(1, PCA_COMPONENTS + 1)
    ]

    missing_columns = [
        column for column in pca_columns
        if column not in reference.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing PCA columns: {missing_columns}"
        )

    original = reference[
        pca_columns
    ].to_numpy(dtype=np.float64)

    # Compare the reconstructed training PCA output.
    difference = np.abs(reconstructed - original)

    max_error = float(difference.max())

    rmse = float(
        np.sqrt(np.mean((reconstructed - original) ** 2))
    )

    matching = np.allclose(
        reconstructed,
        original,
        rtol=RTOL,
        atol=ATOL,
    )

    print("\n========== ORIGINAL PCA COMPARISON ==========")
    print("Reference shape:", original.shape)
    print("Maximum absolute error:", max_error)
    print("RMSE:", rmse)
    print("Numerical match:", matching)

    if not matching:
        raise ValueError(
            "Recovered PCA does not match original F06 results. "
            "Transformer will NOT be saved."
        )

    # Verify the transform method used after serialization.
    transformed = pca.transform(hog_matrix)

    transform_match = np.allclose(
        transformed,
        original,
        rtol=RTOL,
        atol=ATOL,
    )

    print("Training transform match:", transform_match)

    if not transform_match:
        raise ValueError(
            "PCA transform output does not match original results."
        )

    return max_error, rmse


# =========================================================
# SECTION 07: SERIALIZE AND VERIFY PCA
# =========================================================

def save_verified_transformer(pca, hog_columns):
    """Save and reload the verified PCA transformer."""

    MODEL_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the fitted PCA object.
    joblib.dump(
        pca,
        MODEL_PATH
    )

    # Reload the saved transformer.
    loaded_pca = joblib.load(
        MODEL_PATH
    )

    if loaded_pca.n_components_ != PCA_COMPONENTS:
        raise ValueError("Serialized PCA component mismatch.")

    if not np.array_equal(
        loaded_pca.components_,
        pca.components_,
    ):
        raise ValueError(
            "Serialized PCA components differ from original."
        )

    print("\nSerialized PCA verified.")
    print("Model:", MODEL_PATH)

    return loaded_pca


# =========================================================
# SECTION 08: GENERATE RECOVERY REPORT
# =========================================================

def generate_report(
    schema,
    source_hash,
    pca,
    hog_columns,
    max_error,
    rmse,
):
    """Save PCA recovery provenance and verification results."""

    report = {
        "experiment": "F06",
        "status": "recovered_and_verified",
        "partition_used_for_fit": "train",
        "test_partition_accessed": False,
        "training_samples": EXPECTED_SAMPLES,
        "original_hog_features": EXPECTED_HOG_FEATURES,
        "pca_components": PCA_COMPONENTS,
        "random_state": RANDOM_STATE,
        "n_oversamples": N_OVERSAMPLES,
        "iterated_power": ITERATED_POWER,
        "svd_solver": "randomized",
        "explained_variance_ratio": float(
            pca.explained_variance_ratio_.sum()
        ),
        "reference_explained_variance_ratio": (
            schema["explained_variance_ratio"]
        ),
        "maximum_absolute_error": max_error,
        "rmse": rmse,
        "relative_tolerance": RTOL,
        "absolute_tolerance": ATOL,
        "source_sha256": source_hash,
        "pca_feature_order_verified": True,
        "pca_model_file": str(
            MODEL_PATH.relative_to(PROJECT_ROOT)
        ),
        "pca_model_sha256": calculate_sha256(MODEL_PATH),
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "hog_feature_order": hog_columns,
    }

    with RECOVERY_REPORT.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("Recovery report:", RECOVERY_REPORT)


# =========================================================
# SECTION 09: MAIN EXECUTION
# =========================================================

def main():

    print("=" * 70)
    print("F06: PCA TRANSFORMER RECOVERY")
    print("=" * 70)

    print("Scikit-learn:", sklearn.__version__)
    print("NumPy:", np.__version__)

    # Step 1: Verify original artifacts.
    schema, summary, source_hash = (
        load_original_configuration()
    )

    # Step 2: Load original training HOG matrix.
    dataframe, hog_columns, hog_matrix = (
        load_training_matrix()
    )

    # Step 3: Reconstruct original PCA.
    pca, reconstructed, explained_variance = (
        reconstruct_pca(hog_matrix)
    )

    # Step 4: Verify reconstructed PCA.
    max_error, rmse = compare_original_results(
        dataframe,
        hog_matrix,
        pca,
        reconstructed,
    )

    # Step 5: Save only after successful comparison.
    loaded_pca = save_verified_transformer(
        pca,
        hog_columns,
    )

    # Step 6: Save provenance report.
    generate_report(
        schema,
        source_hash,
        loaded_pca,
        hog_columns,
        max_error,
        rmse,
    )

    print("\n" + "=" * 70)
    print("F06 PCA RECOVERY COMPLETED")
    print("=" * 70)

    print("Training samples:", EXPECTED_SAMPLES)
    print("Original HOG features:", EXPECTED_HOG_FEATURES)
    print("PCA components:", PCA_COMPONENTS)
    print("Explained variance:", f"{explained_variance:.6f}")
    print("Maximum absolute error:", max_error)
    print("RMSE:", rmse)

    print("\nRESULT: PCA TRANSFORMER RECOVERED AND VERIFIED.")


if __name__ == "__main__":
    main()
