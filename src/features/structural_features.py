
"""
Chinese Painting Aesthetic Classification

Phase 04: F03 Structural Feature Extraction

Purpose:
    Extract structural descriptors from traditional Chinese paintings.

Feature groups:
    1. Histogram of Oriented Gradients (HOG): 34,596 features
    2. Edge density: 1 feature
    3. Gradient statistics: 13 features

Total:
    34,610 structural descriptors.

Important:
    Artificial padding is excluded using the valid-pixel mask.
    HOG blocks are retained only when their complete image
    region contains valid painting pixels.

Input:
    Grayscale image: 512 x 512, uint8
    Binary mask: 512 x 512, uint8 (0 or 1)
"""

from pathlib import Path

import cv2
import numpy as np
import yaml

from skimage.feature import hog


class StructuralFeatureExtractor:
    """
    Extract mask-aware structural features.

    HOG:
        9 orientations
        16 x 16 pixels per cell
        2 x 2 cells per block

    Edge density:
        Canny edge detection.

    Gradient statistics:
        Magnitude statistics and orientation histogram.
    """

    def __init__(
        self,
        config_path="configs/feature_config.yaml"
    ):
        """Load and validate structural feature configuration."""

        config_path = Path(config_path)

        with config_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            full_config = yaml.safe_load(file)

        self.config = full_config["features"]["structural"]

        if not self.config.get("enabled", False):
            raise ValueError(
                "Structural feature extraction is disabled."
            )

        # -------------------------------------------------
        # SECTION 01: HOG CONFIGURATION
        # -------------------------------------------------

        hog_config = self.config["hog"]

        self.orientations = int(
            hog_config["orientations"]
        )

        self.pixels_per_cell = tuple(
            int(value)
            for value in hog_config["pixels_per_cell"]
        )

        self.cells_per_block = tuple(
            int(value)
            for value in hog_config["cells_per_block"]
        )

        if self.orientations <= 0:
            raise ValueError("Invalid HOG orientations.")

        if len(self.pixels_per_cell) != 2:
            raise ValueError("Invalid HOG cell dimensions.")

        if len(self.cells_per_block) != 2:
            raise ValueError("Invalid HOG block dimensions.")

        if any(value <= 0 for value in self.pixels_per_cell):
            raise ValueError("HOG cell dimensions must be positive.")

        if any(value <= 0 for value in self.cells_per_block):
            raise ValueError("HOG block dimensions must be positive.")

        # -------------------------------------------------
        # SECTION 02: FEATURE CONFIGURATION
        # -------------------------------------------------

        self.edge_density_enabled = bool(
            self.config["edge_density"]
        )

        self.gradient_statistics_enabled = bool(
            self.config["gradient_statistics"]
        )

        if not self.edge_density_enabled:
            raise ValueError(
                "Edge density must be enabled."
            )

        if not self.gradient_statistics_enabled:
            raise ValueError(
                "Gradient statistics must be enabled."
            )

        # Fixed Canny thresholds for reproducibility.
        self.canny_lower_threshold = 50
        self.canny_upper_threshold = 150

        # Gradient orientation histogram configuration.
        self.orientation_bins = 9

        # Expected production dimensions.
        self.expected_height = int(
            full_config["input"]["image_resolution"]
        )

        self.expected_width = int(
            full_config["input"]["image_resolution"]
        )

        # Calculate the expected HOG dimensions.
        self.hog_shape = self._calculate_hog_shape()

        # Generate deterministic feature names.
        self.feature_names = self._build_feature_names()

        if len(self.feature_names) != 34610:
            raise ValueError(
                f"Expected 34610 features; "
                f"generated {len(self.feature_names)}."
            )

    # =================================================
    # SECTION 03: HOG DIMENSION CALCULATION
    # =================================================

    def _calculate_hog_shape(self):
        """Calculate the expected HOG descriptor dimensions."""

        cell_height, cell_width = self.pixels_per_cell

        block_height, block_width = self.cells_per_block

        cells_y = self.expected_height // cell_height

        cells_x = self.expected_width // cell_width

        blocks_y = cells_y - block_height + 1

        blocks_x = cells_x - block_width + 1

        if blocks_y <= 0 or blocks_x <= 0:
            raise ValueError(
                "Image dimensions are insufficient for HOG."
            )

        return (
            blocks_y,
            blocks_x,
            block_height,
            block_width,
            self.orientations,
        )

    # =================================================
    # SECTION 04: FEATURE NAME GENERATION
    # =================================================

    
    def _build_feature_names(self):
        """Generate unique names for every structural descriptor."""

        names = []

        # Extract the HOG block dimensions.
        blocks_y, blocks_x = self.hog_shape[:2]

        block_height, block_width = self.cells_per_block

        # Generate HOG descriptor names.
        for row in range(blocks_y):

            for column in range(blocks_x):

                for cell_y in range(block_height):

                    for cell_x in range(block_width):

                        for orientation in range(self.orientations):

                            names.append(
                                f"hog_r{row:02d}_c{column:02d}_"
                                f"cy{cell_y}_cx{cell_x}_"
                                f"o{orientation:02d}"
                            )

        # Add edge density descriptor.
        names.append("edge_density")

        # Add gradient magnitude statistics.
        names.extend([
            "gradient_magnitude_mean",
            "gradient_magnitude_std",
            "gradient_magnitude_median",
            "gradient_magnitude_p90",
        ])

        # Add gradient orientation histogram descriptors.
        for index in range(self.orientation_bins):

            names.append(
                f"gradient_orientation_hist_{index:02d}"
            )

        return names


    # =================================================
    # SECTION 05: INPUT VALIDATION
    # =================================================

    @staticmethod
    def _validate_inputs(grayscale, mask):
        """Validate image dimensions, data types and binary mask."""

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

        if mask.ndim != 2:
            raise ValueError(
                "Mask must be two-dimensional."
            )

        if grayscale.dtype != np.uint8:
            raise TypeError(
                "Grayscale image must have uint8 data type."
            )

        if mask.dtype != np.uint8:
            raise TypeError(
                "Mask must have uint8 data type."
            )

        if grayscale.shape != mask.shape:
            raise ValueError(
                "Grayscale image and mask dimensions differ."
            )

        if not np.isin(mask, [0, 1]).all():
            raise ValueError(
                "Mask must contain only 0 and 1."
            )

        if mask.sum() == 0:
            raise ValueError(
                "Mask contains no valid painting pixels."
            )

        if grayscale.size == 0:
            raise ValueError(
                "Grayscale image is empty."
            )

    # =================================================
    # SECTION 06: MASK EROSION
    # =================================================

    @staticmethod
    def _create_interior_mask(mask):
        """
        Exclude invalid padding and its immediate boundary.

        A 3 x 3 erosion kernel removes one pixel around
        the boundary between valid and invalid regions.
        """

        binary_mask = mask.astype(np.uint8)

        kernel = np.ones(
            (3, 3),
            dtype=np.uint8
        )

        interior_mask = cv2.erode(
            binary_mask,
            kernel,
            iterations=1
        )

        if interior_mask.sum() == 0:
            raise ValueError(
                "Insufficient valid pixels after mask erosion."
            )

        return interior_mask.astype(bool)

    # =================================================
    # SECTION 07: HOG EXTRACTION
    # =================================================

    def extract_hog(self, grayscale, mask):
        """
        Extract HOG descriptors with complete-block masking.

        A block is valid only if every pixel in its
        corresponding image region is valid.
        """

        # Normalize grayscale intensity to [0, 1].
        normalized = (
            grayscale.astype(np.float32) / 255.0
        )

        # Calculate HOG descriptors.
        descriptors = hog(
            normalized,
            orientations=self.orientations,
            pixels_per_cell=self.pixels_per_cell,
            cells_per_block=self.cells_per_block,
            block_norm="L2-Hys",
            visualize=False,
            transform_sqrt=False,
            feature_vector=False,
            channel_axis=None
        )

        if descriptors.shape != self.hog_shape:
            raise ValueError(
                f"Unexpected HOG shape: {descriptors.shape}"
            )

        # Prepare a fixed-size block validity mask.
        blocks_y, blocks_x = self.hog_shape[:2]

        cell_height, cell_width = self.pixels_per_cell

        block_height, block_width = self.cells_per_block

        region_height = cell_height * block_height

        region_width = cell_width * block_width

        valid_blocks = np.zeros(
            (blocks_y, blocks_x),
            dtype=bool
        )

        # Check the complete image region of every HOG block.
        for row in range(blocks_y):

            for column in range(blocks_x):

                y_start = row * cell_height

                x_start = column * cell_width

                region = mask[
                    y_start:y_start + region_height,
                    x_start:x_start + region_width
                ]

                # Retain only completely valid blocks.
                valid_blocks[row, column] = (
                    region.shape == (
                        region_height,
                        region_width
                    )
                    and np.all(region == 1)
                )

        # Exclude descriptors from invalid blocks.
        descriptors[~valid_blocks] = 0.0

        # Return a deterministic one-dimensional vector.
        return descriptors.reshape(-1).astype(np.float64)

    # =================================================
    # SECTION 08: EDGE DENSITY
    # =================================================

    def extract_edge_density(self, grayscale, interior_mask):
        """
        Calculate the proportion of edge pixels.

        Formula:

            Edge Density = Number of edge pixels
                           / Number of valid pixels
        """

        # Detect edges using fixed Canny thresholds.
        edges = cv2.Canny(
            grayscale,
            self.canny_lower_threshold,
            self.canny_upper_threshold
        )

        # Restrict edge measurements to valid interior pixels.
        valid_edges = (
            (edges > 0) & interior_mask
        )

        valid_pixels = int(
            interior_mask.sum()
        )

        edge_pixels = int(
            valid_edges.sum()
        )

        if valid_pixels == 0:
            raise ValueError(
                "No valid pixels available for edge density."
            )

        return float(
            edge_pixels / valid_pixels
        )

    # =================================================
    # SECTION 09: GRADIENT STATISTICS
    # =================================================

    def extract_gradient_statistics(
        self,
        grayscale,
        interior_mask
    ):
        """
        Extract gradient magnitude and orientation descriptors.

        Four magnitude statistics:
            Mean, standard deviation, median and 90th percentile.

        Nine orientation histogram bins:
            Unsigned gradient orientations in [0, pi).
        """

        # Convert intensity values to float32.
        image = grayscale.astype(np.float32)

        # Calculate horizontal gradients.
        gradient_x = cv2.Sobel(
            image,
            cv2.CV_32F,
            1,
            0,
            ksize=3
        )

        # Calculate vertical gradients.
        gradient_y = cv2.Sobel(
            image,
            cv2.CV_32F,
            0,
            1,
            ksize=3
        )

        # Calculate gradient magnitude.
        magnitude = cv2.magnitude(
            gradient_x,
            gradient_y
        )

        # Calculate unsigned orientation in [0, pi).
        orientation = np.mod(
            np.arctan2(gradient_y, gradient_x),
            np.pi
        )

        # Select only valid interior painting pixels.
        valid_magnitude = magnitude[interior_mask]

        valid_orientation = orientation[interior_mask]

        # Calculate magnitude statistics.
        magnitude_statistics = [
            float(np.mean(valid_magnitude)),
            float(np.std(valid_magnitude)),
            float(np.median(valid_magnitude)),
            float(np.percentile(valid_magnitude, 90)),
        ]

        # Calculate magnitude-weighted orientation histogram.
        histogram, _ = np.histogram(
            valid_orientation,
            bins=self.orientation_bins,
            range=(0, np.pi),
            weights=valid_magnitude
        )

        # Normalize histogram to sum to one.
        histogram = histogram.astype(np.float64)

        histogram_total = histogram.sum()

        if histogram_total > 0:

            histogram /= histogram_total

        else:

            histogram[:] = 0.0

        return np.concatenate([
            np.asarray(
                magnitude_statistics,
                dtype=np.float64
            ),
            histogram
        ])

    # =================================================
    # SECTION 10: COMPLETE FEATURE EXTRACTION
    # =================================================

    def extract(self, grayscale, mask):
        """
        Extract all 34,610 structural descriptors.

        Returns:
            numpy.ndarray:
                One-dimensional float64 feature vector.
        """

        # Validate the input image and mask.
        self._validate_inputs(
            grayscale,
            mask
        )

        # Verify the production resolution.
        if grayscale.shape != (
            self.expected_height,
            self.expected_width
        ):
            raise ValueError(
                f"Expected image dimensions "
                f"{self.expected_height} x {self.expected_width}; "
                f"received {grayscale.shape}."
            )

        # Prepare the mask for edge and gradient measurements.
        interior_mask = self._create_interior_mask(mask)

        # Extract HOG descriptors.
        hog_features = self.extract_hog(
            grayscale,
            mask
        )

        # Extract edge density.
        edge_density = np.asarray([
            self.extract_edge_density(
                grayscale,
                interior_mask
            )
        ], dtype=np.float64)

        # Extract gradient statistics.
        gradient_features = self.extract_gradient_statistics(
            grayscale,
            interior_mask
        )

        # Combine all feature groups.
        features = np.concatenate([
            hog_features,
            edge_density,
            gradient_features
        ])

        # Verify the final feature vector.
        if features.shape != (34610,):
            raise ValueError(
                f"Unexpected feature vector shape: {features.shape}"
            )

        if not np.isfinite(features).all():
            raise ValueError(
                "Non-finite structural feature values detected."
            )

        return features.astype(np.float64)

    # =================================================
    # SECTION 11: FEATURE EXTRACTION WITH NAMES
    # =================================================

    def extract_with_names(self, grayscale, mask):
        """
        Return feature names and their corresponding values.
        """

        features = self.extract(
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
