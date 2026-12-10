
"""
Chinese Painting Aesthetic Classification
Final prediction engine.

Reuses frozen feature extractors, fitted PCA and classifiers.
No model training is performed.

Features:
    1. Original 435-dimensional feature extraction.
    2. Frozen training-fitted PCA transformation.
    3. Original trained classification models.
    4. Feature schema and dimensionality validation.
    5. PCA integrity validation.
    6. Classifier probability validation.
    7. Prediction confidence and processing time.
"""

from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from src.features.color_features import ColorFeatureExtractor
from src.features.texture_features import TextureFeatureExtractor
from src.features.composition_features import CompositionFeatureExtractor
from src.features.structural_features import StructuralFeatureExtractor

from scripts.extract_f06_test_features import load_verified_pca


# ============================================================
# SECTION 01: PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    PROJECT_ROOT
    / "configs/feature_config.yaml"
)

INVENTORY_PATH = (
    PROJECT_ROOT
    / "outputs/features/fused/f07_feature_inventory.json"
)

MODEL_FILES = {
    "LOGISTIC_REGRESSION": "best_logistic_regression.joblib",
    "RANDOM_FOREST": "best_random_forest.joblib",
    "SVM_RBF": "best_svm_rbf.joblib",
}

CLASS_NAMES = {
    "Desolate": "荒寒美",
    "Elegant": "清雅美",
    "Majestic": "气势美",
    "Tranquil": "清幽美",
    "Vibrant": "生机美",
}

EXPECTED_RAW_FEATURES = 34610
EXPECTED_HOG_FEATURES = 34596
EXPECTED_PCA_COMPONENTS = 100
EXPECTED_RETAINED_FEATURES = 14
EXPECTED_STRUCTURAL_FEATURES = 114
EXPECTED_FUSED_FEATURES = 435


# ============================================================
# SECTION 02: PREDICTION ENGINE
# ============================================================

class PaintingPredictor:
    """
    Extract features and classify a preprocessed painting.

    Uses:
        - Original feature extractors.
        - Existing training-fitted PCA.
        - Previously trained classification models.

    No training or refitting is performed.
    """

    def __init__(self):

        # ----------------------------------------------------
        # STEP 01: LOAD ORIGINAL FEATURE INVENTORY
        # ----------------------------------------------------

        if not INVENTORY_PATH.exists():
            raise FileNotFoundError(
                f"Feature inventory not found: {INVENTORY_PATH}"
            )

        with INVENTORY_PATH.open(
            encoding="utf-8"
        ) as file:

            inventory = json.load(file)

        self.groups = inventory["feature_groups"]

        self.group_order = [
            "F01_COLOR",
            "F02_TEXTURE",
            "F04_COMPOSITION",
            "F06_STRUCTURAL",
        ]

        # Reconstruct the original feature ordering.
        self.feature_names = [
            name
            for group in self.group_order
            for name in self.groups[group]["columns"]
        ]

        if len(self.feature_names) != EXPECTED_FUSED_FEATURES:
            raise ValueError(
                "Expected exactly 435 fused features."
            )

        if len(set(self.feature_names)) != EXPECTED_FUSED_FEATURES:
            raise ValueError(
                "Duplicate feature names detected."
            )

        # ----------------------------------------------------
        # STEP 02: INITIALIZE ORIGINAL FEATURE EXTRACTORS
        # ----------------------------------------------------

        self.color = ColorFeatureExtractor(
            config_path=str(CONFIG_PATH)
        )

        self.texture = TextureFeatureExtractor(
            config_path=str(CONFIG_PATH)
        )

        self.composition = CompositionFeatureExtractor(
            config_path=str(CONFIG_PATH)
        )

        self.structural = StructuralFeatureExtractor()

        # ----------------------------------------------------
        # STEP 03: LOAD VERIFIED TRAINING-FITTED PCA
        # ----------------------------------------------------

        self.pca, hog_columns = load_verified_pca()

        # Validate the PCA component count.
        if self.pca.n_components_ != EXPECTED_PCA_COMPONENTS:

            raise ValueError(
                "Expected exactly 100 PCA components."
            )

        # Validate the PCA input feature dimensions.
        if self.pca.n_features_in_ != len(hog_columns):

            raise ValueError(
                "PCA input feature dimension mismatch."
            )

        if len(hog_columns) != EXPECTED_HOG_FEATURES:

            raise ValueError(
                "Expected exactly 34,596 HOG features."
            )

        # ----------------------------------------------------
        # STEP 04: MAP ORIGINAL STRUCTURAL FEATURE INDICES
        # ----------------------------------------------------

        raw_index = {
            name: index
            for index, name in enumerate(
                self.structural.feature_names
            )
        }

        # Validate HOG feature ordering and availability.
        if len(set(hog_columns)) != len(hog_columns):

            raise ValueError(
                "Duplicate HOG feature names detected."
            )

        missing_hog = [
            name
            for name in hog_columns
            if name not in raw_index
        ]

        if missing_hog:

            raise ValueError(
                "HOG feature schema mismatch."
            )

        self.hog_indices = [
            raw_index[name]
            for name in hog_columns
        ]

        # Generate the original 100 PCA feature names.
        self.pca_columns = [
            f"pca_component_{i:03d}"
            for i in range(
                1,
                EXPECTED_PCA_COMPONENTS + 1
            )
        ]

        # Retrieve the original structural feature ordering.
        self.structural_columns = self.groups[
            "F06_STRUCTURAL"
        ]["columns"]

        if len(self.structural_columns) != EXPECTED_STRUCTURAL_FEATURES:

            raise ValueError(
                "Expected exactly 114 structural features."
            )

        # Identify the 14 retained edge/gradient features.
        self.retained_columns = [
            name
            for name in self.structural_columns
            if name not in self.pca_columns
        ]

        if len(self.retained_columns) != EXPECTED_RETAINED_FEATURES:

            raise ValueError(
                "Expected exactly 14 retained features."
            )

        # Validate the original structural feature ordering.
        expected_structural_order = (
            self.pca_columns
            + self.retained_columns
        )

        if self.structural_columns != expected_structural_order:

            raise ValueError(
                "Structural feature ordering mismatch."
            )

        # Match retained feature names to raw descriptors.
        missing_retained = [
            name
            for name in self.retained_columns
            if name not in raw_index
        ]

        if missing_retained:

            raise ValueError(
                "Retained structural feature schema mismatch."
            )

        self.retained_indices = [
            raw_index[name]
            for name in self.retained_columns
        ]

        # ----------------------------------------------------
        # STEP 05: LOAD ORIGINAL TRAINED CLASSIFIERS
        # ----------------------------------------------------

        self.models = {}

        for name, filename in MODEL_FILES.items():

            path = (
                PROJECT_ROOT
                / "models/classification"
                / filename
            )

            if not path.exists():

                raise FileNotFoundError(
                    f"Classification model not found: {path}"
                )

            model = joblib.load(path)

            # Validate model input dimensions.
            if model.n_features_in_ != EXPECTED_FUSED_FEATURES:

                raise ValueError(
                    f"{name}: Invalid feature dimensions."
                )

            # Validate original feature ordering when available.
            if hasattr(model, "feature_names_in_"):

                if list(model.feature_names_in_) != self.feature_names:

                    raise ValueError(
                        f"{name}: Feature ordering mismatch."
                    )

            # Validate the five original class labels.
            if set(model.classes_) != set(CLASS_NAMES):

                raise ValueError(
                    f"{name}: Unexpected class labels."
                )

            self.models[name] = model

        # ----------------------------------------------------
        # INITIALIZATION SUMMARY
        # ----------------------------------------------------

        print("\n========== PREDICTION ENGINE INITIALIZATION ==========")

        print("Feature inventory: PASSED")
        print("Original feature extractors: INITIALIZED")
        print("PCA components:", self.pca.n_components_)
        print("PCA input features:", self.pca.n_features_in_)
        print("Retained structural features:", len(self.retained_indices))
        print("Final structural features:", EXPECTED_STRUCTURAL_FEATURES)
        print("Fused feature dimensions:", EXPECTED_FUSED_FEATURES)

        print("Loaded classifiers:", list(self.models.keys()))

        print("Prediction engine initialization: PASSED")

    # ========================================================
    # SECTION 03: NUMERICAL PRECISION
    # ========================================================

    @staticmethod
    def round_features(values):
        """
        Match the original CSV numerical precision.
        """

        return np.asarray(
            [
                float(f"{v:.12g}")
                for v in values
            ],
            dtype=np.float64
        )

    # ========================================================
    # SECTION 04: FEATURE GROUP VALIDATION
    # ========================================================

    def validate_group(
        self,
        group,
        extractor,
        values
    ):
        """
        Validate feature dimensions and ordering.
        """

        expected = self.groups[group]["columns"]

        # Validate feature names and ordering.
        if list(extractor.feature_names) != expected:

            raise ValueError(
                f"{group}: Schema mismatch."
            )

        values = self.round_features(values)

        # Validate feature dimensions.
        if values.shape != (len(expected),):

            raise ValueError(
                f"{group}: Invalid feature shape."
            )

        # Validate numerical values.
        if not np.isfinite(values).all():

            raise ValueError(
                f"{group}: Non-finite feature values."
            )

        return values

    # ========================================================
    # SECTION 05: ORIGINAL FEATURE EXTRACTION
    # ========================================================

    def extract_features(
        self,
        rgb,
        hsv,
        grayscale,
        mask
    ):
        """
        Generate the original 435-dimensional feature vector.

        Feature groups:
            F01: Color          (91)
            F02: Texture        (70)
            F04: Composition   (160)
            F06: Structural    (114)

        Total: 435 features.
        """

        # ----------------------------------------------------
        # F01: COLOR FEATURES
        # ----------------------------------------------------

        color = self.validate_group(
            "F01_COLOR",
            self.color,
            self.color.extract(
                rgb,
                hsv,
                mask
            )
        )

        # ----------------------------------------------------
        # F02: TEXTURE FEATURES
        # ----------------------------------------------------

        texture = self.validate_group(
            "F02_TEXTURE",
            self.texture,
            self.texture.extract(
                grayscale,
                mask
            )
        )

        # ----------------------------------------------------
        # F04: COMPOSITION FEATURES
        # ----------------------------------------------------

        composition = self.validate_group(
            "F04_COMPOSITION",
            self.composition,
            self.composition.extract(
                rgb,
                grayscale,
                mask
            )
        )

        # ----------------------------------------------------
        # F06: ORIGINAL STRUCTURAL DESCRIPTORS
        # ----------------------------------------------------

        raw = self.round_features(
            self.structural.extract(
                grayscale,
                mask
            )
        )

        if raw.shape != (EXPECTED_RAW_FEATURES,):

            raise ValueError(
                "Invalid structural feature dimensions."
            )

        if not np.isfinite(raw).all():

            raise ValueError(
                "Invalid structural feature values."
            )

        # ----------------------------------------------------
        # APPLY EXISTING PCA TRANSFORMATION
        # ----------------------------------------------------

        # Extract the original HOG descriptors.
        hog = raw[
            self.hog_indices
        ].reshape(1, -1)

        # Apply the frozen training-fitted PCA.
        # No PCA fitting or refitting is performed.
        reduced = self.pca.transform(hog).ravel()

        if reduced.shape != (EXPECTED_PCA_COMPONENTS,):

            raise ValueError(
                "Unexpected PCA output dimensions."
            )

        if not np.isfinite(reduced).all():

            raise ValueError(
                "Invalid PCA transformation values."
            )

        # Retrieve the original 14 edge/gradient features.
        retained = raw[
            self.retained_indices
        ]

        # Reconstruct the original structural feature mapping.
        structural_map = dict(
            zip(
                self.pca_columns + self.retained_columns,
                np.concatenate([
                    reduced,
                    retained
                ])
            )
        )

        # Preserve the original structural feature ordering.
        structural = self.round_features([
            structural_map[name]
            for name in self.structural_columns
        ])

        if structural.shape != (EXPECTED_STRUCTURAL_FEATURES,):

            raise ValueError(
                "Invalid final structural feature dimensions."
            )

        # ----------------------------------------------------
        # F07: ORIGINAL FEATURE FUSION
        # ----------------------------------------------------

        fused = np.concatenate([
            color,
            texture,
            composition,
            structural,
        ])

        if fused.shape != (EXPECTED_FUSED_FEATURES,):

            raise ValueError(
                "Invalid fused feature dimensions."
            )

        if not np.isfinite(fused).all():

            raise ValueError(
                "Invalid fused feature values."
            )

        # Return the original feature schema as a DataFrame.
        return pd.DataFrame(
            [fused],
            columns=self.feature_names
        )

    # ========================================================
    # SECTION 06: CLASSIFICATION
    # ========================================================

    def predict_features(
        self,
        features,
        model_name="LOGISTIC_REGRESSION"
    ):
        """
        Predict an aesthetic class from fused features.
        """

        # Validate classifier selection.
        if model_name not in self.models:

            raise ValueError(
                "Unsupported classifier."
            )

        # Validate input dimensions.
        if features.shape != (1, EXPECTED_FUSED_FEATURES):

            raise ValueError(
                "Expected one 435-feature sample."
            )

        # Validate feature ordering.
        if list(features.columns) != self.feature_names:

            raise ValueError(
                "Prediction feature schema mismatch."
            )

        # Validate numerical input.
        if not np.isfinite(
            features.to_numpy(dtype=np.float64)
        ).all():

            raise ValueError(
                "Invalid prediction features."
            )

        model = self.models[model_name]

        # Preserve the classifier's original input format.
        model_input = (
            features
            if hasattr(model, "feature_names_in_")
            else features.to_numpy(dtype=np.float64)
        )

        # ----------------------------------------------------
        # PERFORM CLASSIFICATION
        # ----------------------------------------------------

        start = time.perf_counter()

        predicted = str(
            model.predict(model_input)[0]
        )

        probabilities = None
        confidence = None

        # ----------------------------------------------------
        # VALIDATE CLASSIFIER PROBABILITIES
        # ----------------------------------------------------

        if hasattr(model, "predict_proba"):

            scores = np.asarray(
                model.predict_proba(model_input)[0],
                dtype=np.float64
            )

            # Validate probability dimensions.
            if scores.shape != (len(model.classes_),):

                raise ValueError(
                    "Classifier probability dimensions mismatch."
                )

            # Validate finite probability values.
            if not np.isfinite(scores).all():

                raise ValueError(
                    "Invalid classifier probability values."
                )

            # Validate probability range.
            if np.any(scores < 0.0) or np.any(scores > 1.0):

                raise ValueError(
                    "Classifier probabilities outside [0, 1]."
                )

            # Validate probability distribution.
            if not np.isclose(
                np.sum(scores),
                1.0,
                atol=1e-6,
                rtol=0.0
            ):

                raise ValueError(
                    "Classifier probabilities do not sum to one."
                )

            # Map probabilities to their corresponding classes.
            probabilities = {
                str(label): float(score)
                for label, score in zip(
                    model.classes_,
                    scores
                )
            }

            # Retrieve predicted-class probability.
            confidence = probabilities[predicted]

        # ----------------------------------------------------
        # CALCULATE CLASSIFICATION TIME
        # ----------------------------------------------------

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        # ----------------------------------------------------
        # RETURN ORIGINAL PREDICTION STRUCTURE
        # ----------------------------------------------------

        return {
            "model": model_name,
            "predicted_class": predicted,
            "chinese_class": CLASS_NAMES[predicted],
            "confidence": confidence,
            "probabilities": probabilities,
            "feature_count": EXPECTED_FUSED_FEATURES,
            "prediction_time_ms": elapsed_ms,
        }

    # ========================================================
    # SECTION 07: COMPLETE PREDICTION PIPELINE
    # ========================================================

    def predict_preprocessed(
        self,
        rgb,
        hsv,
        grayscale,
        mask,
        model_name="LOGISTIC_REGRESSION"
    ):
        """
        Complete feature extraction and classification.

        Input:
            RGB image.
            HSV image.
            Grayscale image.
            Valid-pixel mask.

        Output:
            Predicted aesthetic category.
            Chinese aesthetic category.
            Confidence score when available.
            Class probability distribution when available.
            Prediction time.
            Total prediction pipeline time.
        """

        start = time.perf_counter()

        # Extract original 435-dimensional features.
        features = self.extract_features(
            rgb,
            hsv,
            grayscale,
            mask
        )

        # Perform classification.
        result = self.predict_features(
            features,
            model_name
        )

        # Calculate total prediction pipeline time.
        result["total_time_ms"] = (
            time.perf_counter() - start
        ) * 1000

        return result
