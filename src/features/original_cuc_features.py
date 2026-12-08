
"""
Original CUC-2019 Color and Brightness Features.

Implementation stage 1:
    HSV histogram       24 features
    Color simplicity    1 feature
    RGB histogram       30 features
    Grayscale histogram 16 features

Total: 71 features.

All calculations exclude artificial padding through
the valid-pixel mask.
"""

import numpy as np
import cv2

class OriginalCUCFeatureExtractor:
    """Extract the original paper's color descriptors."""

    def __init__(self):
        """Initialize feature names and dimensions."""

        self.feature_names = []

        # HSV: 16 hue bins and 8 value bins.
        self.feature_names.extend(
            [f"hsv_h_{i:02d}" for i in range(1, 17)]
        )

        self.feature_names.extend(
            [f"hsv_v_{i:02d}" for i in range(1, 9)]
        )

        # Color simplicity.
        self.feature_names.append("color_simplicity")

        # RGB: 10 bins per channel.
        for channel in ["r", "g", "b"]:
            self.feature_names.extend(
                [
                    f"rgb_{channel}_{i:02d}"
                    for i in range(1, 11)
                ]
            )

        # Grayscale: 16 bins.
        self.feature_names.extend(
            [
                f"grayscale_{i:02d}"
                for i in range(1, 17)
            ]
        )

        if len(self.feature_names) != 71:
            raise ValueError("Feature dimension mismatch.")

    @staticmethod
    def _histogram(values, bins, value_range):
        """
        Calculate a normalized histogram.

        Normalization produces relative bin frequencies.
        """

        histogram, _ = np.histogram(
            values,
            bins=bins,
            range=value_range
        )

        total = histogram.sum()

        if total == 0:
            raise ValueError("Empty histogram.")

        return histogram.astype(np.float64) / total

    @staticmethod
    def _validate_inputs(rgb, hsv, grayscale, mask):
        """Validate image representations and mask."""

        if rgb.shape != (512, 512, 3):
            raise ValueError("Invalid RGB dimensions.")

        if hsv.shape != (512, 512, 3):
            raise ValueError("Invalid HSV dimensions.")

        if grayscale.shape != (512, 512):
            raise ValueError("Invalid grayscale dimensions.")

        if mask.shape != (512, 512):
            raise ValueError("Invalid mask dimensions.")

        if not np.isin(mask, [0, 1]).all():
            raise ValueError("Mask must contain only 0 and 1.")

        if mask.sum() == 0:
            raise ValueError("No valid painting pixels.")

    def extract(self, rgb, hsv, grayscale, mask):
        """
        Extract 71 color and brightness descriptors.

        Parameters:
            rgb: RGB image, uint8.
            hsv: Existing OpenCV HSV representation, uint8.
            grayscale: Grayscale image, uint8.
            mask: Binary valid-pixel mask.

        Returns:
            Dictionary containing 71 features.
        """

        self._validate_inputs(
            rgb, hsv, grayscale, mask
        )

        valid = mask == 1

        # Extract valid painting pixels only.
        rgb_pixels = rgb[valid]
        hsv_pixels = hsv[valid]
        gray_pixels = grayscale[valid]

        features = {}

        # ------------------------------------------------
        # 1. HSV HISTOGRAM: 24 FEATURES
        # ------------------------------------------------

        hue = hsv_pixels[:, 0]
        value = hsv_pixels[:, 2]

        hue_hist = self._histogram(
            hue, 16, (0, 180)
        )

        value_hist = self._histogram(
            value, 8, (0, 256)
        )

        for i, score in enumerate(hue_hist, 1):
            features[f"hsv_h_{i:02d}"] = float(score)

        for i, score in enumerate(value_hist, 1):
            features[f"hsv_v_{i:02d}"] = float(score)

        # ------------------------------------------------
        # 2. COLOR SIMPLICITY: 1 FEATURE
        # ------------------------------------------------

        threshold = 0.01 * hue_hist.max()

        color_simplicity = np.count_nonzero(
            hue_hist > threshold
        )

        features["color_simplicity"] = int(
            color_simplicity
        )

        # ------------------------------------------------
        # 3. RGB HISTOGRAM: 30 FEATURES
        # ------------------------------------------------

        for channel_index, channel_name in enumerate(
            ["r", "g", "b"]
        ):

            histogram = self._histogram(
                rgb_pixels[:, channel_index],
                10,
                (0, 256)
            )

            for i, score in enumerate(histogram, 1):

                features[
                    f"rgb_{channel_name}_{i:02d}"
                ] = float(score)

        # ------------------------------------------------
        # 4. GRAYSCALE HISTOGRAM: 16 FEATURES
        # ------------------------------------------------

        gray_hist = self._histogram(
            gray_pixels,
            16,
            (0, 256)
        )

        for i, score in enumerate(gray_hist, 1):

            features[
                f"grayscale_{i:02d}"
            ] = float(score)

        # ------------------------------------------------
        # 5. FINAL VALIDATION
        # ------------------------------------------------

        if len(features) != 71:
            raise ValueError(
                f"Expected 71 features; got {len(features)}"
            )

        values = np.asarray(
            list(features.values()),
            dtype=np.float64
        )

        if not np.isfinite(values).all():
            raise ValueError("Non-finite features detected.")

        return features

    @staticmethod
    def _safe_ratio(numerator, denominator):
        """
        Calculate a ratio safely.

        A zero denominator returns zero.
        This is an explicit implementation convention
        for degenerate regions, not a formula specified
        by the original paper.
        """

        if denominator == 0:
            return 0.0

        return float(numerator / denominator)

    def extract_boundary_features(
        self,
        grayscale,
        mask,
        canny_low=100,
        canny_high=200
    ):
        """
        Extract ten boundary-complexity descriptors.

        E1-E5:
            Regional edge-pixel density.

        E6-E9:
            Spatial symmetry ratios.

        E10:
            Overall edge-pixel density.

        Note:
            The paper specifies Canny detection but does
            not provide these threshold values. The
            defaults are reproducible implementation
            choices and can be evaluated separately.
        """

        # ------------------------------------------------
        # 1. INPUT VALIDATION
        # ------------------------------------------------

        if grayscale.shape != (512, 512):
            raise ValueError(
                "Grayscale image must be 512x512."
            )

        if mask.shape != (512, 512):
            raise ValueError(
                "Mask must be 512x512."
            )

        if not np.isin(mask, [0, 1]).all():
            raise ValueError(
                "Mask must contain only 0 and 1."
            )

        if canny_low < 0 or canny_high <= canny_low:
            raise ValueError(
                "Invalid Canny thresholds."
            )

        # ------------------------------------------------
        # 2. REMOVE ARTIFICIAL PADDING
        # ------------------------------------------------

        valid_y, valid_x = np.where(mask == 1)

        if len(valid_y) == 0:
            raise ValueError(
                "No valid painting pixels."
            )

        y_min = valid_y.min()
        y_max = valid_y.max() + 1

        x_min = valid_x.min()
        x_max = valid_x.max() + 1

        # Crop the actual painting.
        gray = grayscale[
            y_min:y_max,
            x_min:x_max
        ]

        valid_mask = mask[
            y_min:y_max,
            x_min:x_max
        ]

        # The production preprocessing mask should
        # describe one rectangular painting area.
        if not np.all(valid_mask == 1):
            raise ValueError(
                "Valid-pixel mask is not rectangular."
            )

        height, width = gray.shape

        # ------------------------------------------------
        # 3. CANNY EDGE DETECTION
        # ------------------------------------------------

        edges = cv2.Canny(
            gray,
            threshold1=canny_low,
            threshold2=canny_high
        )

        # Convert edges to a binary Boolean array.
        edge_pixels = edges > 0

        # ------------------------------------------------
        # 4. DEFINE FIVE REGIONS
        # ------------------------------------------------

        # Horizontal and vertical midpoints.
        mid_x = width // 2
        mid_y = height // 2

        # Central rectangle boundaries.
        x1 = round(width * 0.25)
        x2 = round(width * 0.75)

        y1 = round(height * 0.25)
        y2 = round(height * 0.75)

        yy, xx = np.indices(
            (height, width)
        )

        # Region 5: central rectangle.
        region5 = (
            (xx >= x1)
            & (xx < x2)
            & (yy >= y1)
            & (yy < y2)
        )

        # Four outer corner regions.
        region1 = (
            (xx < mid_x)
            & (yy < mid_y)
            & (~region5)
        )

        region2 = (
            (xx >= mid_x)
            & (yy < mid_y)
            & (~region5)
        )

        region3 = (
            (xx < mid_x)
            & (yy >= mid_y)
            & (~region5)
        )

        region4 = (
            (xx >= mid_x)
            & (yy >= mid_y)
            & (~region5)
        )

        regions = {
            1: region1,
            2: region2,
            3: region3,
            4: region4,
            5: region5,
        }

        # ------------------------------------------------
        # 5. CALCULATE E1-E5
        # ------------------------------------------------

        boundary = {}

        for region_number, region_mask in regions.items():

            total_pixels = int(
                np.count_nonzero(region_mask)
            )

            detected_edges = int(
                np.count_nonzero(
                    edge_pixels & region_mask
                )
            )

            boundary[
                f"E{region_number}"
            ] = self._safe_ratio(
                detected_edges,
                total_pixels
            )

        E1 = boundary["E1"]
        E2 = boundary["E2"]
        E3 = boundary["E3"]
        E4 = boundary["E4"]

        # ------------------------------------------------
        # 6. CALCULATE E6-E9
        # ------------------------------------------------

        boundary["E6"] = self._safe_ratio(
            E1 + E3,
            E2 + E4
        )

        boundary["E7"] = self._safe_ratio(
            E1 + E2,
            E3 + E4
        )

        boundary["E8"] = self._safe_ratio(
            E1,
            E4
        )

        boundary["E9"] = self._safe_ratio(
            E2,
            E3
        )

        # ------------------------------------------------
        # 7. CALCULATE E10: GLOBAL COMPLEXITY
        # ------------------------------------------------

        total_edges = int(
            np.count_nonzero(edge_pixels)
        )

        total_pixels = int(
            edge_pixels.size
        )

        boundary["E10"] = self._safe_ratio(
            total_edges,
            total_pixels
        )

        # ------------------------------------------------
        # 8. FINAL VALIDATION
        # ------------------------------------------------

        values = np.asarray(
            list(boundary.values()),
            dtype=np.float64
        )

        if len(boundary) != 10:
            raise ValueError(
                "Expected ten boundary descriptors."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Non-finite boundary values detected."
            )

        return boundary

    def extract_dark_channel_features(
        self,
        rgb,
        mask,
        window_size=15
    ):
        """
        Extract ten dark-channel histogram features.

        Method:
            1. Find the minimum across RGB channels.
            2. Apply a local minimum filter.
            3. Calculate a normalized 10-bin histogram.

        Parameters:
            rgb:
                Original RGB uint8 image.

            mask:
                Binary valid-pixel mask.

            window_size:
                Local minimum filter window.
                Default: 15x15.

        Returns:
            Dictionary containing D01-D10.
        """

        # --------------------------------------------
        # 1. VALIDATE INPUTS
        # --------------------------------------------

        if rgb.shape != (512, 512, 3):
            raise ValueError(
                "RGB image must be 512x512x3."
            )

        if rgb.dtype != np.uint8:
            raise ValueError(
                "RGB image must use uint8."
            )

        if mask.shape != (512, 512):
            raise ValueError(
                "Mask must be 512x512."
            )

        if not np.isin(mask, [0, 1]).all():
            raise ValueError(
                "Mask must contain only 0 and 1."
            )

        if window_size < 1 or window_size % 2 == 0:
            raise ValueError(
                "Window size must be a positive odd integer."
            )

        # --------------------------------------------
        # 2. CROP THE VALID PAINTING REGION
        # --------------------------------------------

        valid_y, valid_x = np.where(mask == 1)

        if len(valid_y) == 0:
            raise ValueError(
                "No valid painting pixels."
            )

        y_min = valid_y.min()
        y_max = valid_y.max() + 1

        x_min = valid_x.min()
        x_max = valid_x.max() + 1

        valid_mask = mask[
            y_min:y_max,
            x_min:x_max
        ]

        if not np.all(valid_mask == 1):
            raise ValueError(
                "Valid-pixel mask is not rectangular."
            )

        painting = rgb[
            y_min:y_max,
            x_min:x_max
        ]

        # --------------------------------------------
        # 3. PER-PIXEL RGB MINIMUM
        # --------------------------------------------

        channel_minimum = np.min(
            painting,
            axis=2
        ).astype(np.uint8)

        # --------------------------------------------
        # 4. LOCAL MINIMUM FILTER
        # --------------------------------------------

        kernel = np.ones(
            (window_size, window_size),
            dtype=np.uint8
        )

        dark_channel = cv2.erode(
            channel_minimum,
            kernel,
            borderType=cv2.BORDER_REPLICATE
        )

        # --------------------------------------------
        # 5. EXTRACT TEN HISTOGRAM BINS
        # --------------------------------------------

        histogram = self._histogram(
            dark_channel.ravel(),
            bins=10,
            value_range=(0, 256)
        )

        features = {}

        for index, value in enumerate(
            histogram,
            start=1
        ):

            features[f"D{index:02d}"] = float(value)

        # --------------------------------------------
        # 6. VALIDATE FEATURES
        # --------------------------------------------

        values = np.asarray(
            list(features.values()),
            dtype=np.float64
        )

        if len(features) != 10:
            raise ValueError(
                "Expected ten dark-channel features."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Non-finite dark-channel values."
            )

        if not np.isclose(values.sum(), 1.0):
            raise ValueError(
                "Dark-channel histogram is not normalized."
            )

        return features

    def extract_line_segment_feature(
        self,
        grayscale,
        mask,
        canny_low=100,
        canny_high=200,
        hough_threshold=30,
        min_line_length=20,
        max_line_gap=5
    ):
        """
        Extract one line-segment count descriptor.

        Method:
            1. Crop artificial padding.
            2. Apply Canny edge detection.
            3. Apply Probabilistic Hough Transform.
            4. Count detected line segments.

        Hough parameters are documented experimental
        settings, not verified original-paper settings.
        """

        # --------------------------------------------
        # 1. VALIDATE INPUTS
        # --------------------------------------------

        if grayscale.shape != (512, 512):
            raise ValueError(
                "Grayscale image must be 512x512."
            )

        if mask.shape != (512, 512):
            raise ValueError(
                "Mask must be 512x512."
            )

        if not np.isin(mask, [0, 1]).all():
            raise ValueError(
                "Mask must contain only 0 and 1."
            )

        if canny_low < 0 or canny_high <= canny_low:
            raise ValueError(
                "Invalid Canny thresholds."
            )

        if hough_threshold < 1:
            raise ValueError(
                "Hough threshold must be positive."
            )

        if min_line_length < 1 or max_line_gap < 0:
            raise ValueError(
                "Invalid Hough line parameters."
            )

        # --------------------------------------------
        # 2. CROP VALID PAINTING REGION
        # --------------------------------------------

        valid_y, valid_x = np.where(mask == 1)

        if len(valid_y) == 0:
            raise ValueError(
                "No valid painting pixels."
            )

        y_min = valid_y.min()
        y_max = valid_y.max() + 1

        x_min = valid_x.min()
        x_max = valid_x.max() + 1

        valid_mask = mask[
            y_min:y_max,
            x_min:x_max
        ]

        if not np.all(valid_mask == 1):
            raise ValueError(
                "Valid-pixel mask is not rectangular."
            )

        gray = grayscale[
            y_min:y_max,
            x_min:x_max
        ]

        # --------------------------------------------
        # 3. CANNY EDGE DETECTION
        # --------------------------------------------

        edges = cv2.Canny(
            gray,
            threshold1=canny_low,
            threshold2=canny_high
        )

        # --------------------------------------------
        # 4. PROBABILISTIC HOUGH TRANSFORM
        # --------------------------------------------

        detected_lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=hough_threshold,
            minLineLength=min_line_length,
            maxLineGap=max_line_gap
        )

        # --------------------------------------------
        # 5. COUNT DETECTED SEGMENTS
        # --------------------------------------------

        if detected_lines is None:
            line_count = 0
        else:
            line_count = int(
                len(detected_lines)
            )

        # --------------------------------------------
        # 6. VALIDATE OUTPUT
        # --------------------------------------------

        if line_count < 0:
            raise ValueError(
                "Invalid line-segment count."
            )

        return {
            "line_segment_count": line_count
        }

    @staticmethod
    def _normalize_saliency_map(feature_map):
        """
        Normalize a feature map to the range [0, 1].
        """

        feature_map = feature_map.astype(np.float32)

        minimum = float(feature_map.min())
        maximum = float(feature_map.max())

        if maximum - minimum < 1e-8:
            return np.zeros_like(feature_map)

        return (
            (feature_map - minimum)
            / (maximum - minimum)
        )

    def extract_saliency_feature(
        self,
        rgb,
        mask
    ):
        """
        Extract one mean visual-saliency descriptor.

        This is a Koch-Ullman-inspired center-surround
        implementation, not an exact reproduction of
        the original model.

        Feature channels:
            1. Intensity contrast.
            2. Red-green opponency.
            3. Blue-yellow opponency.
            4. Orientation/gradient contrast.

        Multiple Gaussian scales are used to capture
        visual differences at different spatial levels.

        Returns:
            Dictionary containing one feature: S.
        """

        # --------------------------------------------
        # 1. INPUT VALIDATION
        # --------------------------------------------

        if rgb.shape != (512, 512, 3):
            raise ValueError(
                "RGB image must be 512x512x3."
            )

        if rgb.dtype != np.uint8:
            raise ValueError(
                "RGB image must use uint8."
            )

        if mask.shape != (512, 512):
            raise ValueError(
                "Mask must be 512x512."
            )

        if not np.isin(mask, [0, 1]).all():
            raise ValueError(
                "Mask must contain only 0 and 1."
            )

        # --------------------------------------------
        # 2. CROP VALID PAINTING REGION
        # --------------------------------------------

        valid_y, valid_x = np.where(mask == 1)

        if len(valid_y) == 0:
            raise ValueError(
                "No valid painting pixels."
            )

        y_min = valid_y.min()
        y_max = valid_y.max() + 1

        x_min = valid_x.min()
        x_max = valid_x.max() + 1

        valid_mask = mask[
            y_min:y_max,
            x_min:x_max
        ]

        if not np.all(valid_mask == 1):
            raise ValueError(
                "Valid-pixel mask is not rectangular."
            )

        painting = rgb[
            y_min:y_max,
            x_min:x_max
        ]

        # --------------------------------------------
        # 3. CONVERT RGB TO FLOAT REPRESENTATION
        # --------------------------------------------

        image = painting.astype(
            np.float32
        ) / 255.0

        red = image[:, :, 0]
        green = image[:, :, 1]
        blue = image[:, :, 2]

        # Intensity channel.
        intensity = (
            red + green + blue
        ) / 3.0

        # Color-opponency channels.
        red_green = red - green

        blue_yellow = (
            blue - (red + green) / 2.0
        )

        # --------------------------------------------
        # 4. ORIENTATION FEATURE
        # --------------------------------------------

        gray = cv2.cvtColor(
            painting,
            cv2.COLOR_RGB2GRAY
        ).astype(np.float32) / 255.0

        gradient_x = cv2.Sobel(
            gray,
            cv2.CV_32F,
            1,
            0,
            ksize=3
        )

        gradient_y = cv2.Sobel(
            gray,
            cv2.CV_32F,
            0,
            1,
            ksize=3
        )

        orientation = np.sqrt(
            gradient_x ** 2
            + gradient_y ** 2
        )

        # --------------------------------------------
        # 5. MULTI-SCALE CENTER-SURROUND
        # --------------------------------------------

        feature_channels = [
            intensity,
            red_green,
            blue_yellow,
            orientation
        ]

        surround_pairs = [
            (2.0, 8.0),
            (4.0, 16.0),
            (8.0, 32.0)
        ]

        saliency_maps = []

        for channel in feature_channels:

            for center_sigma, surround_sigma in surround_pairs:

                center = cv2.GaussianBlur(
                    channel,
                    (0, 0),
                    sigmaX=center_sigma,
                    sigmaY=center_sigma
                )

                surround = cv2.GaussianBlur(
                    channel,
                    (0, 0),
                    sigmaX=surround_sigma,
                    sigmaY=surround_sigma
                )

                center_surround = np.abs(
                    center - surround
                )

                normalized = (
                    self._normalize_saliency_map(
                        center_surround
                    )
                )

                saliency_maps.append(
                    normalized
                )

        # --------------------------------------------
        # 6. FUSE SALIENCY MAPS
        # --------------------------------------------

        combined_map = np.mean(
            saliency_maps,
            axis=0
        )

        final_map = self._normalize_saliency_map(
            combined_map
        )

        # --------------------------------------------
        # 7. CALCULATE MEAN SALIENCY
        # --------------------------------------------

        saliency_mean = float(
            np.mean(final_map)
        )

        # --------------------------------------------
        # 8. FINAL VALIDATION
        # --------------------------------------------

        if not np.isfinite(saliency_mean):
            raise ValueError(
                "Invalid saliency value."
            )

        if not 0.0 <= saliency_mean <= 1.0:
            raise ValueError(
                "Saliency value outside [0, 1]."
            )

        return {
            "saliency_mean": saliency_mean
        }

    def extract_blur_feature(
        self,
        grayscale,
        mask,
        threshold=500.0
    ):
                
        """
        Extract the Fourier-based frequency descriptor.

        Reference:
            Ke, Tang and Jing, CVPR 2006.

        Original reference threshold:
            5.0

        Experimental threshold:
            500.0

        Selection:
            Dataset-wide robustness experiment using
            395 training paintings.

        Monotonic blur response:
            98.48% at threshold 500.

        Important:
            Threshold 500 is a documented experimental
            adaptation, not the original paper setting.
        """

        # --------------------------------------------
        # 1. INPUT VALIDATION
        # --------------------------------------------

        if grayscale.shape != (512, 512):
            raise ValueError(
                "Grayscale image must be 512x512."
            )

        if mask.shape != (512, 512):
            raise ValueError(
                "Mask must be 512x512."
            )

        if not np.isin(mask, [0, 1]).all():
            raise ValueError(
                "Mask must contain only 0 and 1."
            )

        if threshold <= 0:
            raise ValueError(
                "Threshold must be positive."
            )

        # --------------------------------------------
        # 2. CROP VALID PAINTING REGION
        # --------------------------------------------

        valid_y, valid_x = np.where(mask == 1)

        if len(valid_y) == 0:
            raise ValueError(
                "No valid painting pixels."
            )

        y_min = valid_y.min()
        y_max = valid_y.max() + 1

        x_min = valid_x.min()
        x_max = valid_x.max() + 1

        valid_mask = mask[
            y_min:y_max,
            x_min:x_max
        ]

        if not np.all(valid_mask == 1):
            raise ValueError(
                "Valid-pixel mask is not rectangular."
            )

        gray = grayscale[
            y_min:y_max,
            x_min:x_max
        ]

        # --------------------------------------------
        # 3. TWO-DIMENSIONAL FOURIER TRANSFORM
        # --------------------------------------------

        fourier_transform = np.fft.fft2(
            gray.astype(np.float64)
        )

        frequency_magnitude = np.abs(
            fourier_transform
        )

        # --------------------------------------------
        # 4. COUNT FREQUENCIES ABOVE THRESHOLD
        # --------------------------------------------

        frequency_count = int(
            np.count_nonzero(
                frequency_magnitude > threshold
            )
        )

        total_pixels = int(gray.size)

        # --------------------------------------------
        # 5. NORMALIZED FREQUENCY SCORE
        # --------------------------------------------

        blur_score = float(
            frequency_count / total_pixels
        )

        # --------------------------------------------
        # 6. FINAL VALIDATION
        # --------------------------------------------

        if not np.isfinite(blur_score):
            raise ValueError(
                "Invalid blur feature."
            )

        if not 0.0 <= blur_score <= 1.0:
            raise ValueError(
                "Blur score outside [0, 1]."
            )

        return {
            "blur_frequency_score": blur_score
        }

    def extract_contrast_feature(self, rgb, mask):
        """
        Extract the RGB histogram-based contrast descriptor.

        Based on Section 3.2, item 10, of:
        Zhan, Gao and Xie (2019).

        Method:
            1. Exclude artificial padding.
            2. Calculate 256-bin histograms for R, G and B.
            3. Add the three histograms.
            4. Find the interval containing the middle
               98% of histogram energy.
            5. Return the interval width.

        Returns:
            Dictionary containing contrast_C.

        The percentile-bin boundary implementation is
        a discrete operational interpretation of the
        paper's histogram-energy interval.
        """

        # --------------------------------------------
        # 1. INPUT VALIDATION
        # --------------------------------------------

        if rgb.shape != (512, 512, 3):
            raise ValueError(
                "RGB image must be 512x512x3."
            )

        if rgb.dtype != np.uint8:
            raise ValueError(
                "RGB image must use uint8."
            )

        if mask.shape != (512, 512):
            raise ValueError(
                "Mask must be 512x512."
            )

        if not np.isin(mask, [0, 1]).all():
            raise ValueError(
                "Mask must contain only 0 and 1."
            )

        # --------------------------------------------
        # 2. SELECT VALID PAINTING PIXELS
        # --------------------------------------------

        valid_pixels = rgb[mask == 1]

        if valid_pixels.size == 0:
            raise ValueError(
                "No valid painting pixels."
            )

        # --------------------------------------------
        # 3. CALCULATE RGB HISTOGRAMS
        # --------------------------------------------

        red_histogram = np.histogram(
            valid_pixels[:, 0],
            bins=256,
            range=(0, 256)
        )[0]

        green_histogram = np.histogram(
            valid_pixels[:, 1],
            bins=256,
            range=(0, 256)
        )[0]

        blue_histogram = np.histogram(
            valid_pixels[:, 2],
            bins=256,
            range=(0, 256)
        )[0]

        # --------------------------------------------
        # 4. COMBINE THREE HISTOGRAMS
        # --------------------------------------------

        combined_histogram = (
            red_histogram
            + green_histogram
            + blue_histogram
        )

        total_energy = int(
            combined_histogram.sum()
        )

        if total_energy == 0:
            raise ValueError(
                "Combined histogram is empty."
            )

        # --------------------------------------------
        # 5. NORMALIZED CUMULATIVE HISTOGRAM
        # --------------------------------------------

        cumulative_histogram = np.cumsum(
            combined_histogram
        ) / total_energy

        # --------------------------------------------
        # 6. FIND MIDDLE 98% ENERGY INTERVAL
        # --------------------------------------------

        lower_bin = int(
            np.searchsorted(
                cumulative_histogram,
                0.01,
                side="left"
            )
        )

        upper_bin = int(
            np.searchsorted(
                cumulative_histogram,
                0.99,
                side="left"
            )
        )

        # --------------------------------------------
        # 7. CALCULATE CONTRAST WIDTH
        # --------------------------------------------

        contrast = float(
            upper_bin - lower_bin
        )

        # --------------------------------------------
        # 8. FINAL VALIDATION
        # --------------------------------------------

        if not np.isfinite(contrast):
            raise ValueError(
                "Invalid contrast value."
            )

        if not 0 <= contrast <= 255:
            raise ValueError(
                "Contrast outside valid range."
            )

        return {
            "contrast_C": contrast
        }

    def extract_neighborhood_difference_features(
        self,
        grayscale,
        mask,
        canny_low=100,
        canny_high=200
    ):
        """
        Extract 25 experimental neighborhood-difference
        descriptors around detected boundary pixels.

        N01-N24:
            Mean normalized absolute intensity difference
            between each boundary pixel and one of its
            24 surrounding 5x5 neighborhood positions.

        N25:
            Mean normalized gradient magnitude at
            detected boundary pixels.

        Important:
            This is a documented experimental adaptation.
            It is not an exact reproduction of Gao et al.
            (2017).

        Returns:
            Dictionary containing N01-N25.
        """

        # --------------------------------------------
        # 1. INPUT VALIDATION
        # --------------------------------------------

        if grayscale.shape != (512, 512):
            raise ValueError(
                "Grayscale image must be 512x512."
            )

        if grayscale.dtype != np.uint8:
            raise ValueError(
                "Grayscale image must use uint8."
            )

        if mask.shape != (512, 512):
            raise ValueError(
                "Mask must be 512x512."
            )

        if not np.isin(mask, [0, 1]).all():
            raise ValueError(
                "Mask must contain only 0 and 1."
            )

        if canny_low < 0 or canny_high <= canny_low:
            raise ValueError(
                "Invalid Canny thresholds."
            )

        # --------------------------------------------
        # 2. CROP VALID PAINTING REGION
        # --------------------------------------------

        valid_y, valid_x = np.where(mask == 1)

        if len(valid_y) == 0:
            raise ValueError(
                "No valid painting pixels."
            )

        y_min = valid_y.min()
        y_max = valid_y.max() + 1

        x_min = valid_x.min()
        x_max = valid_x.max() + 1

        valid_mask = mask[
            y_min:y_max,
            x_min:x_max
        ]

        if not np.all(valid_mask == 1):
            raise ValueError(
                "Valid-pixel mask is not rectangular."
            )

        gray = grayscale[
            y_min:y_max,
            x_min:x_max
        ]

        height, width = gray.shape

        # --------------------------------------------
        # 3. DETECT BOUNDARY PIXELS
        # --------------------------------------------

        edges = cv2.Canny(
            gray,
            threshold1=canny_low,
            threshold2=canny_high
        )

        boundary_mask = edges > 0

        boundary_count = int(
            np.count_nonzero(boundary_mask)
        )

        if boundary_count == 0:
            raise ValueError(
                "No boundary pixels detected."
            )

        # Convert grayscale values to float.
        gray_float = gray.astype(
            np.float32
        )

        # --------------------------------------------
        # 4. DEFINE 24 NEIGHBORHOOD POSITIONS
        # --------------------------------------------

        offsets = [
            (dy, dx)
            for dy in range(-2, 3)
            for dx in range(-2, 3)
            if not (dy == 0 and dx == 0)
        ]

        features = {}

        # --------------------------------------------
        # 5. CALCULATE N01-N24
        # --------------------------------------------

        for index, (dy, dx) in enumerate(
            offsets,
            start=1
        ):

            # Define source boundaries.
            source_y_start = max(0, -dy)
            source_y_end = min(height, height - dy)

            source_x_start = max(0, -dx)
            source_x_end = min(width, width - dx)

            # Select boundary pixels at valid locations.
            source_edges = boundary_mask[
                source_y_start:source_y_end,
                source_x_start:source_x_end
            ]

            # Corresponding source intensities.
            source_pixels = gray_float[
                source_y_start:source_y_end,
                source_x_start:source_x_end
            ]

            # Neighboring intensities.
            neighbor_pixels = gray_float[
                source_y_start + dy:source_y_end + dy,
                source_x_start + dx:source_x_end + dx
            ]

            # Keep only valid boundary comparisons.
            differences = np.abs(
                source_pixels[source_edges]
                - neighbor_pixels[source_edges]
            )

            if differences.size == 0:
                feature_value = 0.0

            else:
                feature_value = float(
                    np.mean(differences) / 255.0
                )

            features[f"N{index:02d}"] = feature_value

        # --------------------------------------------
        # 6. CALCULATE GRADIENT MAGNITUDE
        # --------------------------------------------

        gradient_x = cv2.Sobel(
            gray_float,
            cv2.CV_32F,
            1,
            0,
            ksize=3
        )

        gradient_y = cv2.Sobel(
            gray_float,
            cv2.CV_32F,
            0,
            1,
            ksize=3
        )

        gradient_magnitude = np.sqrt(
            gradient_x ** 2
            + gradient_y ** 2
        )

        boundary_gradients = gradient_magnitude[
            boundary_mask
        ]

        # Maximum theoretical magnitude for
        # 3x3 Sobel derivatives on uint8 images.
        maximum_gradient = 1020.0 * np.sqrt(2.0)

        normalized_gradient = np.clip(
            boundary_gradients / maximum_gradient,
            0.0,
            1.0
        )

        features["N25"] = float(
            np.mean(normalized_gradient)
        )

        # --------------------------------------------
        # 7. FINAL VALIDATION
        # --------------------------------------------

        values = np.asarray(
            list(features.values()),
            dtype=np.float64
        )

        if len(features) != 25:
            raise ValueError(
                "Expected 25 neighborhood descriptors."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Non-finite neighborhood features."
            )

        if not np.all(
            (values >= 0.0) & (values <= 1.0)
        ):
            raise ValueError(
                "Neighborhood features outside [0, 1]."
            )

        return features
