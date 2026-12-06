
"""
Chinese Painting Aesthetic Classification

Phase 04: Texture Feature Extraction (F02)

Purpose:
    Extract texture descriptors from traditional Chinese paintings.

Feature groups:
    1. Gray-Level Co-occurrence Matrix (GLCM)
    2. Local Binary Patterns (LBP)

GLCM:
    Distances: 1, 2, 4
    Angles: 0, 45, 90, 135 degrees
    Properties: Contrast, dissimilarity, homogeneity,
                energy and correlation.

LBP:
    Method: Uniform
    Radius: 1
    Points: 8
    Histogram bins: 10

Output:
    A deterministic 70-dimensional feature vector.

Important:
    Artificial padding pixels are excluded from calculations.
"""

from pathlib import Path

import numpy as np
import yaml

from skimage.feature import (
    graycomatrix,
    graycoprops,
    local_binary_pattern,
)


class TextureFeatureExtractor:
    """
    Extract mask-aware GLCM and LBP texture descriptors.

    GLCM contributes 60 features.
    LBP contributes 10 features.
    Total output: 70 features.
    """

    def __init__(
        self,
        config_path="configs/feature_config.yaml"
    ):
        """Load and validate texture extraction parameters."""

        config_path = Path(config_path)

        with config_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            config = yaml.safe_load(file)

        self.config = config["features"]["texture"]

        if not self.config.get("enabled", False):
            raise ValueError(
                "Texture feature extraction is disabled."
            )

        # -------------------------------------------------
        # SECTION 01: GLCM CONFIGURATION
        # -------------------------------------------------

        self.distances = [
            int(value)
            for value in self.config["glcm"]["distances"]
        ]

        self.angles = [
            float(value)
            for value in self.config["glcm"]["angles"]
        ]

        self.glcm_properties = list(
            self.config["glcm"]["properties"]
        )

        self.glcm_levels = 256

        expected_properties = [
            "contrast",
            "dissimilarity",
            "homogeneity",
            "energy",
            "correlation",
        ]

        if self.glcm_properties != expected_properties:
            raise ValueError(
                "Unsupported GLCM property configuration."
            )

        if not self.distances or any(
            distance <= 0 for distance in self.distances
        ):
            raise ValueError(
                "GLCM distances must be positive."
            )

        if not self.angles:
            raise ValueError(
                "GLCM angles cannot be empty."
            )

        if any(
            angle < 0 or angle >= np.pi
            for angle in self.angles
        ):
            raise ValueError(
                "GLCM angles must be in the range [0, pi)."
            )

        # -------------------------------------------------
        # SECTION 02: LBP CONFIGURATION
        # -------------------------------------------------

        self.lbp_method = self.config["lbp"]["method"]

        self.lbp_radius = int(
            self.config["lbp"]["radius"]
        )

        self.lbp_points = int(
            self.config["lbp"]["points"]
        )

        self.lbp_bins = int(
            self.config["lbp"]["bins"]
        )

        if self.lbp_method != "uniform":
            raise ValueError(
                "Only uniform LBP is supported."
            )

        if self.lbp_radius <= 0:
            raise ValueError(
                "LBP radius must be positive."
            )

        if self.lbp_points <= 0:
            raise ValueError(
                "LBP points must be positive."
            )

        # Uniform LBP produces P + 2 possible patterns.
        if self.lbp_bins != self.lbp_points + 2:
            raise ValueError(
                "Uniform LBP requires P + 2 histogram bins."
            )

        # Generate deterministic feature names.
        self.feature_names = self._build_feature_names()

        if len(self.feature_names) != 70:
            raise ValueError(
                "Expected exactly 70 texture features."
            )

    # =================================================
    # SECTION 03: FEATURE NAME GENERATION
    # =================================================

    def _build_feature_names(self):
        """Generate stable names for all texture descriptors."""

        names = []

        # GLCM feature names.
        for distance in self.distances:

            for angle_index, angle in enumerate(self.angles):

                angle_degrees = int(
                    round(np.degrees(angle))
                )

                for property_name in self.glcm_properties:

                    names.append(
                        f"glcm_d{distance}_a{angle_degrees}_"
                        f"{property_name}"
                    )

        # LBP histogram feature names.
        for index in range(self.lbp_bins):

            names.append(
                f"lbp_uniform_hist_{index:02d}"
            )

        return names

    # =================================================
    # SECTION 04: INPUT VALIDATION
    # =================================================

    @staticmethod
    def _validate_inputs(grayscale, mask):
        """Validate grayscale image and binary mask."""

        if not isinstance(grayscale, np.ndarray):
            raise TypeError(
                "Grayscale image must be a NumPy array."
            )

        if not isinstance(mask, np.ndarray):
            raise TypeError(
                "Mask must be a NumPy array."
            )

        if grayscale.ndim != 2:
            raise ValueError(
                "Grayscale image must be two-dimensional."
            )

        if grayscale.shape != mask.shape:
            raise ValueError(
                "Grayscale and mask dimensions must match."
            )

        if grayscale.dtype != np.uint8:
            raise TypeError(
                "Grayscale image must use uint8."
            )

        if mask.dtype != np.uint8:
            raise TypeError(
                "Mask must use uint8."
            )

        if not np.isin(mask, [0, 1]).all():
            raise ValueError(
                "Mask must contain only zero and one."
            )

        if not np.any(mask == 1):
            raise ValueError(
                "Mask contains no valid painting pixels."
            )

    # =================================================
    # SECTION 05: VALID IMAGE REGION
    # =================================================

    @staticmethod
    def _get_valid_region(grayscale, mask):
        """
        Extract the bounding rectangle of valid painting pixels.

        The production preprocessing mask represents the original
        painting as a centered rectangular valid region.
        """

        valid_coordinates = np.argwhere(mask == 1)

        top, left = valid_coordinates.min(axis=0)

        bottom, right = valid_coordinates.max(axis=0) + 1

        # Crop grayscale and corresponding mask.
        cropped_gray = grayscale[
            top:bottom,
            left:right
        ]

        cropped_mask = mask[
            top:bottom,
            left:right
        ]

        # Verify that the valid region is rectangular.
        if not np.all(cropped_mask == 1):
            raise ValueError(
                "Non-rectangular valid mask detected."
            )

        return cropped_gray

    # =================================================
    # SECTION 06: MASK-AWARE GLCM MATRIX
    # =================================================

    def _calculate_masked_glcm(
        self,
        grayscale,
        distance,
        angle
    ):
        """
        Construct a GLCM using only valid pixel pairs.

        A pixel pair is accepted only when both pixels
        belong to the original painting.

        This prevents artificial padding from contributing
        to texture statistics.

        The resulting matrix is symmetric and normalized.
        """

        height, width = grayscale.shape

        # Calculate the spatial offset.
        row_offset = -int(
            round(np.sin(angle) * distance)
        )

        col_offset = int(
            round(np.cos(angle) * distance)
        )

        # Determine overlapping image coordinates.
        row_start = max(0, -row_offset)

        row_end = min(
            height,
            height - row_offset
        )

        col_start = max(0, -col_offset)

        col_end = min(
            width,
            width - col_offset
        )

        if row_start >= row_end or col_start >= col_end:
            raise ValueError(
                "GLCM offset exceeds image dimensions."
            )

        # Extract the first and second pixel regions.
        first = grayscale[
            row_start:row_end,
            col_start:col_end
        ]

        second = grayscale[
            row_start + row_offset:row_end + row_offset,
            col_start + col_offset:col_end + col_offset
        ]

        # Accept only pairs fully inside the valid region.
        valid_pairs = (
            (first >= 0)
            & (second >= 0)
        )

        # The cropped input contains only valid painting pixels.
        # Therefore, all pixel pairs inside this crop are valid.
        if not np.any(valid_pairs):
            raise ValueError(
                "No valid GLCM pixel pairs found."
            )

        # Convert each gray-level pair into one integer index.
        pair_indices = (
            first.astype(np.int64) * self.glcm_levels
            + second.astype(np.int64)
        )

        # Count all gray-level co-occurrences.
        counts = np.bincount(
            pair_indices.ravel(),
            minlength=self.glcm_levels ** 2
        )

        glcm = counts.reshape(
            self.glcm_levels,
            self.glcm_levels
        ).astype(np.float64)

        # Symmetrize the co-occurrence matrix.
        glcm = glcm + glcm.T

        total = glcm.sum()

        if total == 0:
            raise ValueError(
                "GLCM contains no co-occurrences."
            )

        # Normalize the matrix.
        glcm /= total

        return glcm

    # =================================================
    # SECTION 07: GLCM FEATURE EXTRACTION
    # =================================================

    def extract_glcm_features(self, grayscale):
        """
        Extract five GLCM properties across all configured
        distances and angles.

        Output:
            60 numerical descriptors.
        """

        features = []

        for distance in self.distances:

            for angle in self.angles:

                # Construct the mask-aware GLCM.
                matrix = self._calculate_masked_glcm(
                    grayscale,
                    distance,
                    angle
                )

                # graycoprops expects a four-dimensional matrix.
                glcm_4d = matrix[:, :, np.newaxis, np.newaxis]

                # Calculate all configured GLCM properties.
                for property_name in self.glcm_properties:

                    value = graycoprops(
                        glcm_4d,
                        property_name
                    )[0, 0]

                    features.append(
                        float(value)
                    )

        return np.asarray(
            features,
            dtype=np.float64
        )

    # =================================================
    # SECTION 08: LBP FEATURE EXTRACTION
    # =================================================

    def extract_lbp_features(self, grayscale):
        """
        Calculate uniform LBP and its normalized histogram.

        The valid painting region is cropped before LBP
        calculation, avoiding artificial padding pixels.
        """

        # Calculate local binary patterns.
        lbp_image = local_binary_pattern(
            grayscale,
            P=self.lbp_points,
            R=self.lbp_radius,
            method=self.lbp_method
        )

        # Select valid pixel patterns.
        lbp_values = lbp_image.ravel()

        # Uniform LBP produces P + 2 possible patterns.
        histogram, _ = np.histogram(
            lbp_values,
            bins=np.arange(
                self.lbp_bins + 1
            ),
            range=(0, self.lbp_bins)
        )

        histogram = histogram.astype(
            np.float64
        )

        total = histogram.sum()

        if total == 0:
            raise ValueError(
                "LBP histogram contains no valid samples."
            )

        # L1 normalization.
        histogram /= total

        return histogram

    # =================================================
    # SECTION 09: COMPLETE TEXTURE EXTRACTION
    # =================================================

    def extract(self, grayscale, mask):
        """
        Extract the complete 70-dimensional texture vector.

        Parameters:
            grayscale:
                uint8 grayscale image of shape (H, W).

            mask:
                uint8 binary mask with values 0 and 1.

        Returns:
            NumPy float64 feature vector of length 70.
        """

        # Validate input arrays.
        self._validate_inputs(
            grayscale,
            mask
        )

        # Remove artificial padding using the valid crop.
        valid_grayscale = self._get_valid_region(
            grayscale,
            mask
        )

        # Extract GLCM descriptors.
        glcm_features = self.extract_glcm_features(
            valid_grayscale
        )

        # Extract LBP descriptors.
        lbp_features = self.extract_lbp_features(
            valid_grayscale
        )

        # Combine both feature groups.
        feature_vector = np.concatenate(
            [
                glcm_features,
                lbp_features
            ]
        )

        # Validate feature vector dimensions.
        if feature_vector.shape != (70,):
            raise RuntimeError(
                f"Expected 70 features, got {len(feature_vector)}."
            )

        # Validate numerical integrity.
        if not np.isfinite(feature_vector).all():
            raise ValueError(
                "Non-finite texture features detected."
            )

        return feature_vector

    # =================================================
    # SECTION 10: NAMED FEATURE EXTRACTION
    # =================================================

    def extract_with_names(self, grayscale, mask):
        """Return named texture descriptors."""

        feature_vector = self.extract(
            grayscale,
            mask
        )

        return dict(
            zip(
                self.feature_names,
                feature_vector.tolist()
            )
        )
