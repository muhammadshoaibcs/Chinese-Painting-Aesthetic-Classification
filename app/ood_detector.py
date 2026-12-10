
"""
Chinese Painting Aesthetic Classification

Out-of-Distribution (OOD) Input Screening

Purpose:
    Identify uploaded images whose structural feature
    representation is substantially different from
    the reference Chinese painting training distribution.

Method:
    1. Extract original structural descriptors.
    2. Apply the existing training-fitted PCA transformer.
    3. Retain the original 14 edge/gradient features.
    4. Standardize the 114-dimensional representation.
    5. Compare against training paintings using
       nearest-neighbour distance.

Important:
    - Does not refit PCA.
    - Does not modify the original classifiers.
    - Does not access independent test labels.
    - Uses training paintings only for reference.
    - This is a novelty screening mechanism, not a
      guaranteed semantic painting detector.
"""

from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.features.structural_features import (
    StructuralFeatureExtractor
)


class PaintingOODDetector:
    """Screen uploaded images against the training distribution."""

    def __init__(self, percentile=99.0):
        """Load the verified structural model and training reference."""

        self.project_root = Path(__file__).resolve().parents[1]

        self.pca_path = (
            self.project_root
            / "models/f06/f06_hog_pca.joblib"
        )

        self.recovery_report_path = (
            self.project_root
            / "models/f06/f06_pca_recovery_report.json"
        )

        self.training_features_path = (
            self.project_root
            / "outputs/features/structural_reduced/"
            / "train_structural_reduced_features.csv"
        )


        self.percentile = float(percentile)

        # Validate the OOD rejection percentile.
        if (
            not np.isfinite(self.percentile)
            or not 0.0 <= self.percentile <= 100.0
        ):
            raise ValueError(
                "OOD percentile must be between 0 and 100."
            )

        self.expected_raw_features = 34610
        self.expected_hog_features = 34596
        self.expected_pca_components = 100
        self.expected_retained_features = 14
        self.expected_reduced_features = 114

        self.metadata_columns = [
            "sample_id",
            "filename",
            "class_name",
            "split",
            "original_sha256",
            "extraction_time_ms",
        ]

        self._load_reference_artifacts()

        self._fit_reference_distribution()

    @staticmethod
    def calculate_sha256(path):
        """Calculate the SHA256 hash of a file."""

        digest = hashlib.sha256()

        with Path(path).open("rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                digest.update(chunk)

        return digest.hexdigest()

    def _load_reference_artifacts(self):
        """Load and validate the original PCA and extractor."""

        required_files = [
            self.pca_path,
            self.recovery_report_path,
            self.training_features_path,
        ]

        for path in required_files:

            if not path.is_file():

                raise FileNotFoundError(
                    f"Required OOD artifact missing: {path}"
                )

        with self.recovery_report_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            report = json.load(file)

        if report.get("status") != "recovered_and_verified":

            raise ValueError(
                "The original PCA recovery is not verified."
            )

        if report.get("partition_used_for_fit") != "train":

            raise ValueError(
                "OOD screening requires training-fitted PCA."
            )

        actual_hash = self.calculate_sha256(
            self.pca_path
        )

        if actual_hash != report["pca_model_sha256"]:

            raise ValueError(
                "PCA model integrity verification failed."
            )

        self.pca = joblib.load(self.pca_path)

        if self.pca.n_components_ != self.expected_pca_components:

            raise ValueError("Unexpected PCA component count.")

        if self.pca.n_features_in_ != self.expected_hog_features:

            raise ValueError("Unexpected PCA input dimensions.")

        # Initialize the original structural extractor.
        self.extractor = StructuralFeatureExtractor()

        self.raw_feature_names = list(
            self.extractor.feature_names
        )

        if len(self.raw_feature_names) != self.expected_raw_features:

            raise ValueError(
                "Unexpected structural feature schema."
            )


        # Reuse the original HOG feature ordering.
        hog_columns = report["hog_feature_order"]

        # Validate HOG feature uniqueness.
        if len(set(hog_columns)) != len(hog_columns):
            raise ValueError(
                "Duplicate HOG feature names detected."
            )

        if len(hog_columns) != self.expected_hog_features:
            raise ValueError(
                "Invalid HOG feature ordering."
            )


        feature_index = {
            name: index
            for index, name in enumerate(
                self.raw_feature_names
            )
        }

        missing_hog = [
            name
            for name in hog_columns
            if name not in feature_index
        ]

        if missing_hog:

            raise ValueError(
                "HOG feature schema mismatch."
            )

        self.hog_indices = np.asarray(
            [
                feature_index[name]
                for name in hog_columns
            ],
            dtype=np.int64
        )

        # Generate the original 100 PCA feature names.
        self.pca_columns = [
            f"pca_component_{index:03d}"
            for index in range(
                1,
                self.expected_pca_components + 1
            )
        ]

        # Identify the 14 retained edge/gradient features.
        self.training_reference = pd.read_csv(
            self.training_features_path,
            dtype={"sample_id": str}
        )

        # Validate required training metadata columns.
        missing_metadata = [
            column
            for column in self.metadata_columns
            if column not in self.training_reference.columns
        ]

        if missing_metadata:
            raise ValueError(
                f"Missing training metadata columns: {missing_metadata}"
            )

        self.feature_columns = [
            column
            for column in self.training_reference.columns
            if column not in self.metadata_columns
        ]

        self.retained_columns = [
            column
            for column in self.feature_columns
            if column not in self.pca_columns
        ]

        if len(self.retained_columns) != self.expected_retained_features:

            raise ValueError(
                "Unexpected retained structural feature count."
            )

        expected_order = (
            self.pca_columns + self.retained_columns
        )

        if self.feature_columns != expected_order:

            raise ValueError(
                "Training structural feature ordering mismatch."
            )

        # Match the retained feature names to the raw extractor.
        missing_retained = [
            name
            for name in self.retained_columns
            if name not in feature_index
        ]

        if missing_retained:

            raise ValueError(
                "Retained feature schema mismatch."
            )

        self.retained_indices = np.asarray(
            [
                feature_index[name]
                for name in self.retained_columns
            ],
            dtype=np.int64
        )

        print("\n========== OOD SCREENING INITIALIZATION ==========")
        print("PCA integrity: PASSED")
        print("PCA components:", self.pca.n_components_)
        print("Raw structural features:", len(self.raw_feature_names))
        print("Retained features:", len(self.retained_columns))

    def _fit_reference_distribution(self):
        """Build the training-only nearest-neighbour reference."""

        reference = self.training_reference

        if len(reference) != 395:

            raise ValueError(
                f"Expected 395 training paintings, found {len(reference)}."
            )

        if not reference["split"].eq("train").all():

            raise ValueError(
                "Non-training samples detected in OOD reference."
            )

        if reference["sample_id"].duplicated().any():

            raise ValueError(
                "Duplicate training sample IDs detected."
            )

        if reference["original_sha256"].duplicated().any():

            raise ValueError(
                "Duplicate training image hashes detected."
            )

        X_train = reference[
            self.feature_columns
        ].to_numpy(dtype=np.float64)

        if X_train.shape != (
            395,
            self.expected_reduced_features
        ):

            raise ValueError(
                f"Unexpected OOD reference dimensions: {X_train.shape}"
            )

        if not np.isfinite(X_train).all():

            raise ValueError(
                "Invalid values in OOD training reference."
            )

        # Fit scaling exclusively on training features.
        self.scaler = StandardScaler()

        X_scaled = self.scaler.fit_transform(
            X_train
        )

        # Build the nearest-neighbour index.
        self.neighbors = NearestNeighbors(
            n_neighbors=2,
            metric="euclidean",
            algorithm="auto"
        )

        self.neighbors.fit(X_scaled)

        # Calculate leave-one-out nearest-neighbour distances.
        # The first neighbour is the sample itself (distance 0).
        distances, _ = self.neighbors.kneighbors(
            X_scaled,
            n_neighbors=2
        )

        leave_one_out_distances = distances[:, 1]

        # Establish the rejection threshold from training only.
        self.distance_threshold = float(
            np.percentile(
                leave_one_out_distances,
                self.percentile
            )
        )

        if (
            not np.isfinite(self.distance_threshold)
            or self.distance_threshold <= 0
        ):

            raise ValueError(
                "Invalid OOD distance threshold."
            )

        print("Training reference samples:", len(X_train))
        print("Reference feature dimensions:", X_train.shape[1])
        print("Threshold percentile:", self.percentile)
        print(
            "OOD distance threshold:",
            round(self.distance_threshold, 6)
        )
        print("OOD reference initialization: PASSED")

    def extract_reduced_features(self, grayscale, mask):
        """Extract the exact 114-dimensional structural representation."""

        raw_features = self.extractor.extract(
            grayscale,
            mask
        )

        raw_features = np.asarray(
            raw_features,
            dtype=np.float64
        )

        if raw_features.shape != (
            self.expected_raw_features,
        ):

            raise ValueError(
                f"Unexpected raw feature shape: {raw_features.shape}"
            )

        if not np.isfinite(raw_features).all():

            raise ValueError(
                "Invalid raw structural feature values."
            )

        # Preserve the numerical precision used by test extraction.
        raw_features = np.asarray(
            [
                float(f"{value:.12g}")
                for value in raw_features
            ],
            dtype=np.float64
        )

        # Extract HOG descriptors in the original PCA order.
        hog_vector = raw_features[
            self.hog_indices
        ].reshape(1, -1)

        # Apply the existing training-fitted PCA.
        pca_features = self.pca.transform(
            hog_vector
        ).reshape(-1)

        # Preserve the original 14 edge/gradient features.
        retained_features = raw_features[
            self.retained_indices
        ]

        reduced_features = np.concatenate([
            pca_features,
            retained_features
        ])


        # Validate final reduced feature dimensions.
        if reduced_features.shape != (
            self.expected_reduced_features,
        ):
            raise ValueError(
                "Invalid reduced structural feature dimensions."
            )

        # Validate numerical integrity of reduced features.
        if not np.isfinite(reduced_features).all():
            raise ValueError(
                "Non-finite reduced structural features."
            )

        return reduced_features

    def evaluate(self, grayscale, mask):
        """Determine whether an image falls within the reference distribution."""

        features = self.extract_reduced_features(
            grayscale,
            mask
        )

        scaled_features = self.scaler.transform(
            features.reshape(1, -1)
        )

        # Calculate distance to the nearest training painting.
        distance = float(
            self.neighbors.kneighbors(
                scaled_features,
                n_neighbors=1
            )[0][0, 0]
        )

        accepted = (
            distance <= self.distance_threshold
        )

        return {
            "accepted": bool(accepted),
            "distance": distance,
            "threshold": self.distance_threshold,
            "percentile": self.percentile,
            "method": "training_structural_nearest_neighbor",
        }
