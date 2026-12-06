
"""
Chinese Painting Aesthetic Classification

Phase 04: F04 Composition Feature Extraction

Purpose:
    Extract spatial composition descriptors using a 4x4 grid.

Feature groups:
    1. Regional RGB color statistics: 96
    2. Regional brightness statistics: 32
    3. Regional edge density: 16
    4. Regional valid-pixel ratio: 16

Total:
    160 composition descriptors.

Important:
    Artificial padding is excluded from image statistics.
    Only valid painting pixels contribute to regional statistics.
"""

from pathlib import Path

import cv2
import numpy as np
import yaml


class CompositionFeatureExtractor:
    """
    Extract mask-aware spatial composition descriptors.

    Each painting is divided into a configurable spatial grid.

    Every region contributes:
        6 RGB statistics
        2 brightness statistics
        1 edge density
        1 valid-pixel ratio
    """

    def __init__(
        self,
        config_path="configs/feature_config.yaml"
    ):
        """Load and validate composition configuration."""

        config_path = Path(config_path)

        with config_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            full_config = yaml.safe_load(file)

        self.config = full_config["features"]["composition"]

        if not self.config.get("enabled", False):
            raise ValueError(
                "Composition feature extraction is disabled."
            )

        # -------------------------------------------------
        # SECTION 01: SPATIAL GRID CONFIGURATION
        # -------------------------------------------------

        grid = self.config["spatial_grid"]

        if len(grid) != 2:
            raise ValueError(
                "Spatial grid must contain two dimensions."
            )

        self.grid_rows = int(grid[0])
        self.grid_columns = int(grid[1])

        if self.grid_rows <= 0 or self.grid_columns <= 0:
            raise ValueError(
                "Spatial grid dimensions must be positive."
            )

        # -------------------------------------------------
        # SECTION 02: FEATURE CONFIGURATION
        # -------------------------------------------------

        self.regional_color_enabled = bool(
            self.config["regional_color_statistics"]
        )

        self.regional_brightness_enabled = bool(
            self.config["regional_brightness_statistics"]
        )

        self.edge_density_enabled = bool(
            self.config["edge_density"]
        )

        self.valid_pixel_ratio_enabled = bool(
            self.config["valid_pixel_ratio"]
        )

        if not all([
            self.regional_color_enabled,
            self.regional_brightness_enabled,
            self.edge_density_enabled,
            self.valid_pixel_ratio_enabled,
        ]):
            raise ValueError(
                "All four composition feature groups must be enabled."
            )

        # -------------------------------------------------
        # SECTION 03: IMAGE CONFIGURATION
        # -------------------------------------------------

        self.expected_resolution = int(
            full_config["input"]["image_resolution"]
        )

        self.expected_height = self.expected_resolution
        self.expected_width = self.expected_resolution

        # Fixed Canny thresholds for reproducibility.
        self.canny_lower_threshold = 50
        self.canny_upper_threshold = 150

        # Generate deterministic feature names.
        self.feature_names = self._build_feature_names()

        expected_features = (
            self.grid_rows
            * self.grid_columns
            * 10
        )

        if len(self.feature_names) != expected_features:
            raise ValueError(
                f"Expected {expected_features} composition features; "
                f"generated {len(self.feature_names)}."
            )

    # =================================================
    # SECTION 04: FEATURE NAME GENERATION
    # =================================================

    def _build_feature_names(self):
        """Generate unique names for every spatial descriptor."""

        names = []

        for row in range(self.grid_rows):

            for column in range(self.grid_columns):

                prefix = f"region_r{row:02d}_c{column:02d}"

                # Six regional RGB statistics.
                for channel in ["r", "g", "b"]:

                    names.append(
                        f"{prefix}_rgb_{channel}_mean"
                    )

                    names.append(
                        f"{prefix}_rgb_{channel}_std"
                    )

                # Two brightness statistics.
                names.extend([
                    f"{prefix}_brightness_mean",
                    f"{prefix}_brightness_std",
                ])

                # Regional edge density.
                names.append(
                    f"{prefix}_edge_density"
                )

                # Proportion of valid painting pixels.
                names.append(
                    f"{prefix}_valid_pixel_ratio"
                )

        return names

    # =================================================
    # SECTION 05: INPUT VALIDATION
    # =================================================

    @staticmethod
    def _validate_inputs(rgb, grayscale, mask):
        """Validate RGB, grayscale and binary mask inputs."""

        if not all(
            isinstance(array, np.ndarray)
            for array in [rgb, grayscale, mask]
        ):
            raise TypeError(
                "All inputs must be NumPy arrays."
            )

        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(
                "RGB image must have three channels."
            )

        if grayscale.ndim != 2:
            raise ValueError(
                "Grayscale image must be two-dimensional."
            )

        if mask.ndim != 2:
            raise ValueError(
                "Mask must be two-dimensional."
            )

        if any(
            array.dtype != np.uint8
            for array in [rgb, grayscale, mask]
        ):
            raise TypeError(
                "All input arrays must use uint8."
            )

        if rgb.shape[:2] != grayscale.shape:
            raise ValueError(
                "RGB and grayscale dimensions differ."
            )

        if grayscale.shape != mask.shape:
            raise ValueError(
                "Grayscale and mask dimensions differ."
            )

        if not np.isin(mask, [0, 1]).all():
            raise ValueError(
                "Mask must contain only 0 and 1."
            )

        if not np.any(mask == 1):
            raise ValueError(
                "Mask contains no valid painting pixels."
            )

        if rgb.size == 0:
            raise ValueError(
                "RGB image is empty."
            )

    # =================================================
    # SECTION 06: SPATIAL GRID GENERATION
    # =================================================

    def _get_grid_boundaries(self):
        """Calculate deterministic spatial region boundaries."""

        y_boundaries = np.linspace(
            0,
            self.expected_height,
            self.grid_rows + 1,
            dtype=int
        )

        x_boundaries = np.linspace(
            0,
            self.expected_width,
            self.grid_columns + 1,
            dtype=int
        )

        return y_boundaries, x_boundaries

    # =================================================
    # SECTION 07: MASK INTERIOR GENERATION
    # =================================================

    @staticmethod
    def _create_interior_mask(mask):
        """Remove the immediate boundary around artificial padding."""

        kernel = np.ones(
            (3, 3),
            dtype=np.uint8
        )

        interior = cv2.erode(
            mask,
            kernel,
            iterations=1
        )

        return interior.astype(bool)

    # =================================================
    # SECTION 08: REGIONAL FEATURE EXTRACTION
    # =================================================

    def _extract_region_features(
        self,
        rgb_region,
        grayscale_region,
        mask_region,
        interior_region,
        edges_region
    ):
        """Calculate the ten descriptors for one spatial region."""

        features = []

        # Select only valid painting pixels.
        valid_pixels = mask_region == 1

        valid_count = int(valid_pixels.sum())

        total_pixels = int(mask_region.size)

        if total_pixels == 0:
            raise ValueError(
                "Empty spatial region encountered."
            )

        # -------------------------------------------------
        # GROUP 01: REGIONAL RGB COLOR STATISTICS
        # -------------------------------------------------

        if self.regional_color_enabled:

            if valid_count > 0:

                valid_rgb = rgb_region[valid_pixels].astype(
                    np.float64
                ) / 255.0

                for channel in range(3):

                    channel_values = valid_rgb[:, channel]

                    features.append(
                        float(np.mean(channel_values))
                    )

                    features.append(
                        float(np.std(channel_values))
                    )

            else:

                features.extend([0.0] * 6)

        # -------------------------------------------------
        # GROUP 02: REGIONAL BRIGHTNESS STATISTICS
        # -------------------------------------------------

        if self.regional_brightness_enabled:

            if valid_count > 0:

                brightness = (
                    grayscale_region[valid_pixels].astype(
                        np.float64
                    ) / 255.0
                )

                features.append(
                    float(np.mean(brightness))
                )

                features.append(
                    float(np.std(brightness))
                )

            else:

                features.extend([0.0, 0.0])

        # -------------------------------------------------
        # GROUP 03: REGIONAL EDGE DENSITY
        # -------------------------------------------------

        if self.edge_density_enabled:

            valid_interior = interior_region

            interior_count = int(
                valid_interior.sum()
            )

            if interior_count > 0:

                edge_count = int(
                    (
                        (edges_region > 0)
                        & valid_interior
                    ).sum()
                )

                edge_density = (
                    edge_count / interior_count
                )

            else:

                edge_density = 0.0

            features.append(
                float(edge_density)
            )

        # -------------------------------------------------
        # GROUP 04: VALID-PIXEL RATIO
        # -------------------------------------------------

        if self.valid_pixel_ratio_enabled:

            valid_ratio = (
                valid_count / total_pixels
            )

            features.append(
                float(valid_ratio)
            )

        return features

    # =================================================
    # SECTION 09: COMPLETE FEATURE EXTRACTION
    # =================================================

    def extract(self, rgb, grayscale, mask):
        """
        Extract all spatial composition descriptors.

        Returns:
            numpy.ndarray:
                One-dimensional float64 feature vector.
        """

        # Validate all input arrays.
        self._validate_inputs(
            rgb,
            grayscale,
            mask
        )

        # Verify production image dimensions.
        expected_shape = (
            self.expected_height,
            self.expected_width
        )

        if grayscale.shape != expected_shape:
            raise ValueError(
                f"Expected dimensions {expected_shape}; "
                f"received {grayscale.shape}."
            )

        # Prepare mask for edge measurements.
        interior_mask = self._create_interior_mask(mask)

        # Calculate edges once for the entire image.
        edges = cv2.Canny(
            grayscale,
            self.canny_lower_threshold,
            self.canny_upper_threshold
        )

        # Obtain spatial region boundaries.
        y_boundaries, x_boundaries = (
            self._get_grid_boundaries()
        )

        features = []

        # Process every spatial region.
        for row in range(self.grid_rows):

            for column in range(self.grid_columns):

                y_start = y_boundaries[row]
                y_end = y_boundaries[row + 1]

                x_start = x_boundaries[column]
                x_end = x_boundaries[column + 1]

                # Extract corresponding regional arrays.
                rgb_region = rgb[
                    y_start:y_end,
                    x_start:x_end
                ]

                grayscale_region = grayscale[
                    y_start:y_end,
                    x_start:x_end
                ]

                mask_region = mask[
                    y_start:y_end,
                    x_start:x_end
                ]

                interior_region = interior_mask[
                    y_start:y_end,
                    x_start:x_end
                ]

                edges_region = edges[
                    y_start:y_end,
                    x_start:x_end
                ]

                # Calculate regional descriptors.
                region_features = self._extract_region_features(
                    rgb_region,
                    grayscale_region,
                    mask_region,
                    interior_region,
                    edges_region
                )

                features.extend(region_features)

        # Convert to deterministic numerical representation.
        feature_vector = np.asarray(
            features,
            dtype=np.float64
        )

        expected_features = (
            self.grid_rows
            * self.grid_columns
            * 10
        )

        if feature_vector.shape != (expected_features,):
            raise ValueError(
                f"Unexpected feature vector shape: "
                f"{feature_vector.shape}"
            )

        if not np.isfinite(feature_vector).all():
            raise ValueError(
                "Non-finite composition features detected."
            )

        return feature_vector

    # =================================================
    # SECTION 10: FEATURE EXTRACTION WITH NAMES
    # =================================================

    def extract_with_names(self, rgb, grayscale, mask):
        """Return named composition descriptors."""

        features = self.extract(
            rgb,
            grayscale,
            mask
        )

        if len(features) != len(self.feature_names):
            raise ValueError(
                "Feature names and values do not match."
            )

        return dict(
            zip(
                self.feature_names,
                features.tolist()
            )
        )
