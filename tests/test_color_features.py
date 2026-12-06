
"""
Chinese Painting Aesthetic Classification

Phase 04: Automated Color Feature Tests

Purpose:
    Validate RGB histograms, HSV histograms,
    color moments, mask handling and invalid inputs.

Testing framework:
    Pytest
"""

import cv2
import numpy as np
import pytest

from src.features.color_features import ColorFeatureExtractor


# =====================================================
# SECTION 01: TEST FIXTURE
# =====================================================

@pytest.fixture
def extractor():
    """Initialize the production color feature extractor."""

    return ColorFeatureExtractor(
        "configs/feature_config.yaml"
    )


# =====================================================
# SECTION 02: SYNTHETIC IMAGE GENERATOR
# =====================================================

def create_rgb_image(
    height=512,
    width=512,
    color=(120, 160, 200)
):
    """Create a synthetic RGB image."""

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    image[:, :] = color

    return image


def create_hsv_image(rgb):
    """Convert RGB image into OpenCV HSV representation."""

    return cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2HSV
    )


def create_mask(height=512, width=512):
    """Create a fully valid binary mask."""

    return np.ones(
        (height, width),
        dtype=np.uint8
    )


# =====================================================
# TEST 01: FEATURE VECTOR DIMENSIONS
# =====================================================

def test_feature_vector_dimensions(extractor):
    """Verify the expected 91-dimensional output."""

    rgb = create_rgb_image()
    hsv = create_hsv_image(rgb)
    mask = create_mask()

    features = extractor.extract(rgb, hsv, mask)

    assert features.shape == (91,)

    assert len(extractor.feature_names) == 91


# =====================================================
# TEST 02: FEATURE DATA TYPE
# =====================================================

def test_feature_data_type(extractor):
    """Verify float64 feature representation."""

    rgb = create_rgb_image()
    hsv = create_hsv_image(rgb)
    mask = create_mask()

    features = extractor.extract(rgb, hsv, mask)

    assert features.dtype == np.float64


# =====================================================
# TEST 03: RGB HISTOGRAM NORMALIZATION
# =====================================================

def test_rgb_histogram_normalization(extractor):
    """Verify that each RGB histogram sums to one."""

    rgb = create_rgb_image()
    hsv = create_hsv_image(rgb)
    mask = create_mask()

    features = extractor.extract(rgb, hsv, mask)

    rgb_histograms = features[:48].reshape(3, 16)

    for histogram in rgb_histograms:

        assert np.isclose(
            histogram.sum(),
            1.0
        )


# =====================================================
# TEST 04: HSV HISTOGRAM NORMALIZATION
# =====================================================

def test_hsv_histogram_normalization(extractor):
    """Verify independent HSV histogram normalization."""

    rgb = create_rgb_image()
    hsv = create_hsv_image(rgb)
    mask = create_mask()

    features = extractor.extract(rgb, hsv, mask)

    hsv_histograms = [
        features[48:66],
        features[66:74],
        features[74:82]
    ]

    for histogram in hsv_histograms:

        assert np.isclose(
            histogram.sum(),
            1.0
        )


# =====================================================
# TEST 05: COLOR MOMENTS
# =====================================================

def test_constant_image_color_moments(extractor):
    """Verify moments for constant RGB channels."""

    rgb = create_rgb_image(
        color=(100, 150, 200)
    )

    hsv = create_hsv_image(rgb)
    mask = create_mask()

    features = extractor.extract(rgb, hsv, mask)

    # RGB moments occupy the final nine positions.
    moments = features[82:].reshape(3, 3)

    expected_means = [100, 150, 200]

    for channel in range(3):

        assert np.isclose(
            moments[channel, 0],
            expected_means[channel]
        )

        assert np.isclose(
            moments[channel, 1],
            0.0
        )

        assert np.isclose(
            moments[channel, 2],
            0.0
        )


# =====================================================
# TEST 06: PADDING EXCLUSION
# =====================================================

def test_padding_exclusion(extractor):
    """Verify that artificial padding does not affect features."""

    rgb = create_rgb_image(
        color=(120, 160, 200)
    )

    hsv = create_hsv_image(rgb)

    mask = create_mask()

    # Mark the upper 100 rows as artificial padding.
    mask[:100, :] = 0

    # Introduce different RGB values into padding.
    rgb_with_padding = rgb.copy()

    rgb_with_padding[:100, :] = [255, 0, 0]

    hsv_with_padding = create_hsv_image(
        rgb_with_padding
    )

    # Extract features from the original valid content.
    features = extractor.extract(
        rgb,
        hsv,
        mask
    )

    # Extract features after modifying padding.
    modified_features = extractor.extract(
        rgb_with_padding,
        hsv_with_padding,
        mask
    )

    # Padding changes must not affect the feature vector.
    assert np.allclose(
        features,
        modified_features
    )


# =====================================================
# TEST 07: BINARY MASK VALIDATION
# =====================================================

def test_invalid_mask_values(extractor):
    """Reject masks containing values other than zero and one."""

    rgb = create_rgb_image()
    hsv = create_hsv_image(rgb)

    mask = create_mask()

    mask[0, 0] = 255

    with pytest.raises(ValueError):

        extractor.extract(rgb, hsv, mask)


# =====================================================
# TEST 08: EMPTY VALID REGION
# =====================================================

def test_empty_mask(extractor):
    """Reject masks without valid painting pixels."""

    rgb = create_rgb_image()
    hsv = create_hsv_image(rgb)

    mask = np.zeros(
        (512, 512),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        extractor.extract(rgb, hsv, mask)


# =====================================================
# TEST 09: INVALID IMAGE DIMENSIONS
# =====================================================

def test_invalid_rgb_dimensions(extractor):
    """Reject RGB images without three channels."""

    rgb = np.zeros(
        (512, 512),
        dtype=np.uint8
    )

    hsv = np.zeros(
        (512, 512, 3),
        dtype=np.uint8
    )

    mask = create_mask()

    with pytest.raises(ValueError):

        extractor.extract(rgb, hsv, mask)


# =====================================================
# TEST 10: MASK DIMENSION MISMATCH
# =====================================================

def test_mask_dimension_mismatch(extractor):
    """Reject masks with incorrect dimensions."""

    rgb = create_rgb_image()
    hsv = create_hsv_image(rgb)

    mask = np.ones(
        (256, 256),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        extractor.extract(rgb, hsv, mask)


# =====================================================
# TEST 11: NON-FINITE VALUES
# =====================================================

def test_feature_values_are_finite(extractor):
    """Verify that extracted values are finite."""

    rgb = create_rgb_image()
    hsv = create_hsv_image(rgb)
    mask = create_mask()

    features = extractor.extract(rgb, hsv, mask)

    assert np.isfinite(features).all()


# =====================================================
# TEST 12: FEATURE NAMES
# =====================================================

def test_feature_names(extractor):
    """Verify unique feature names."""

    names = extractor.feature_names

    assert len(names) == 91

    assert len(set(names)) == 91

    assert names[0] == "rgb_R_hist_00"

    assert names[48] == "hsv_H_hist_00"

    assert names[82] == "rgb_R_mean"


# =====================================================
# TEST 13: NAMED FEATURE EXTRACTION
# =====================================================

def test_extract_with_names(extractor):
    """Verify dictionary-based feature extraction."""

    rgb = create_rgb_image()
    hsv = create_hsv_image(rgb)
    mask = create_mask()

    result = extractor.extract_with_names(
        rgb,
        hsv,
        mask
    )

    assert len(result) == 91

    assert "rgb_R_mean" in result

    assert "hsv_H_hist_00" in result

    assert all(
        np.isfinite(value)
        for value in result.values()
    )
