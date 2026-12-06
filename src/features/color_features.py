
"""
Chinese Painting Aesthetic Classification

Phase 04: Color Feature Extraction

Purpose:
    Extract numerical color descriptors from traditional
    Chinese paintings.

Feature groups:
    1. RGB color histograms
    2. HSV color histograms
    3. RGB color moments

Important:
    Binary masks exclude artificial padding pixels.

Output:
    A deterministic 91-dimensional feature vector
    using the current feature configuration.
"""

from pathlib import Path

import numpy as np
import yaml


class ColorFeatureExtractor:
    """
    Extract mask-aware color features from Chinese paintings.

    RGB histograms:
        16 bins per channel.

    HSV histograms:
        18 hue bins, 8 saturation bins and 8 value bins.

    RGB moments:
        Mean, standard deviation and skewness per channel.
    """

    def __init__(self, config_path="configs/feature_config.yaml"):
        """Load and validate color extraction parameters."""

        config_path = Path(config_path)

        with config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        self.config = config["features"]["color"]

        if not self.config.get("enabled", False):
            raise ValueError("Color feature extraction is disabled.")

        # Read histogram configurations.
        self.rgb_bins = int(
            self.config["rgb_histogram"]["bins"]
        )

        self.hsv_bins = [
            int(self.config["hsv_histogram"]["hue_bins"]),
            int(self.config["hsv_histogram"]["saturation_bins"]),
            int(self.config["hsv_histogram"]["value_bins"]),
        ]

        self.moment_statistics = self.config[
            "color_moments"
        ]["statistics"]

        # Validate supported statistical descriptors.
        if self.moment_statistics != [
            "mean", "std", "skewness"
        ]:
            raise ValueError(
                "Unsupported color moment configuration."
            )

        if self.rgb_bins <= 0 or any(
            bins <= 0 for bins in self.hsv_bins
        ):
            raise ValueError("Histogram bins must be positive.")

        # Construct stable feature names.
        self.feature_names = self._build_feature_names()

    def _build_feature_names(self):
        """Generate names corresponding to vector positions."""

        names = []

        # RGB histogram names.
        for channel in ["R", "G", "B"]:
            for index in range(self.rgb_bins):
                names.append(
                    f"rgb_{channel}_hist_{index:02d}"
                )

        # HSV histogram names.
        for channel, bins in zip(
            ["H", "S", "V"],
            self.hsv_bins
        ):
            for index in range(bins):
                names.append(
                    f"hsv_{channel}_hist_{index:02d}"
                )

        # RGB statistical moment names.
        for channel in ["R", "G", "B"]:
            for statistic in self.moment_statistics:
                names.append(
                    f"rgb_{channel}_{statistic}"
                )

        return names

    @staticmethod
    def _validate_images(rgb, hsv, mask):
        """Validate image dimensions, types and mask values."""

        if not isinstance(rgb, np.ndarray):
            raise TypeError("RGB image must be a NumPy array.")

        if not isinstance(hsv, np.ndarray):
            raise TypeError("HSV image must be a NumPy array.")

        if not isinstance(mask, np.ndarray):
            raise TypeError("Mask must be a NumPy array.")

        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("RGB image must have three channels.")

        if hsv.ndim != 3 or hsv.shape[2] != 3:
            raise ValueError("HSV image must have three channels.")

        if rgb.shape != hsv.shape:
            raise ValueError("RGB and HSV dimensions must match.")

        if mask.shape != rgb.shape[:2]:
            raise ValueError("Mask dimensions must match images.")

        if rgb.dtype != np.uint8 or hsv.dtype != np.uint8:
            raise TypeError("RGB and HSV images must use uint8.")

        if mask.dtype != np.uint8:
            raise TypeError("Mask must use uint8.")

        if not np.isin(mask, [0, 1]).all():
            raise ValueError("Mask must contain only 0 and 1.")

        if not np.any(mask == 1):
            raise ValueError("Mask contains no valid painting pixels.")

    @staticmethod
    def _normalized_histogram(values, bins, value_range):
        """Calculate a normalized histogram."""

        histogram, _ = np.histogram(
            values,
            bins=bins,
            range=value_range
        )

        histogram = histogram.astype(np.float64)

        total = histogram.sum()

        if total == 0:
            raise ValueError("Histogram contains no valid samples.")

        return histogram / total

    @staticmethod
    def _calculate_moments(values):
        """
        Calculate mean, standard deviation and skewness.

        Skewness is the standardized third central moment.
        Constant channels receive zero skewness.
        """

        values = values.astype(np.float64)

        mean = float(np.mean(values))

        standard_deviation = float(np.std(values))

        if standard_deviation < 1e-12:
            skewness = 0.0
        else:
            centered = values - mean

            skewness = float(
                np.mean(centered ** 3)
                / (standard_deviation ** 3)
            )

        return [
            mean,
            standard_deviation,
            skewness
        ]

    def extract(self, rgb, hsv, mask):
        """
        Extract the complete color feature vector.

        Parameters:
            rgb: RGB image, uint8, shape (H, W, 3).
            hsv: OpenCV-compatible HSV image, uint8.
            mask: Binary mask, uint8, values 0 and 1.

        Returns:
            A NumPy float64 vector containing 91 features.
        """

        # Validate all inputs.
        self._validate_images(rgb, hsv, mask)

        # Select only original painting pixels.
        valid_rgb = rgb[mask == 1]

        valid_hsv = hsv[mask == 1]

        features = []

        # -------------------------------------------------
        # SECTION 01: RGB HISTOGRAMS
        # -------------------------------------------------

        for channel in range(3):

            histogram = self._normalized_histogram(
                valid_rgb[:, channel],
                bins=self.rgb_bins,
                value_range=(0, 256)
            )

            features.extend(histogram.tolist())

        # -------------------------------------------------
        # SECTION 02: HSV HISTOGRAMS
        # -------------------------------------------------

        # OpenCV uint8 HSV ranges:
        # Hue:        0 to 179
        # Saturation: 0 to 255
        # Value:      0 to 255

        hsv_ranges = [
            (0, 180),
            (0, 256),
            (0, 256)
        ]

        for channel, bins, value_range in zip(
            range(3),
            self.hsv_bins,
            hsv_ranges
        ):

            histogram = self._normalized_histogram(
                valid_hsv[:, channel],
                bins=bins,
                value_range=value_range
            )

            features.extend(histogram.tolist())

        # -------------------------------------------------
        # SECTION 03: RGB COLOR MOMENTS
        # -------------------------------------------------

        for channel in range(3):

            moments = self._calculate_moments(
                valid_rgb[:, channel]
            )

            features.extend(moments)

        # Convert to a numerical feature vector.
        feature_vector = np.asarray(
            features,
            dtype=np.float64
        )

        # Verify feature vector integrity.
        if feature_vector.shape != (91,):
            raise RuntimeError(
                f"Expected 91 features, got {len(feature_vector)}."
            )

        if not np.isfinite(feature_vector).all():
            raise ValueError("Non-finite feature values detected.")

        return feature_vector

    def extract_with_names(self, rgb, hsv, mask):
        """Return feature names and their corresponding values."""

        vector = self.extract(rgb, hsv, mask)

        return dict(zip(self.feature_names, vector.tolist()))
