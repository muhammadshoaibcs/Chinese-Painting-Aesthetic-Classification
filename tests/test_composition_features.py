
"""
Chinese Painting Aesthetic Classification

Phase 04: F04 Composition Feature Tests

Purpose:
    Verify the correctness, reliability and reproducibility
    of the spatial composition feature extractor.

Feature groups:
    1. Regional RGB statistics: 96
    2. Regional brightness statistics: 32
    3. Regional edge density: 16
    4. Regional valid-pixel ratio: 16

Total:
    160 features.

Testing framework:
    Pytest

Important:
    All tests use synthetic images.
    No original CUC-2019 dataset files are modified.
"""

import cv2
import numpy as np
import pytest

from src.features.composition_features import (
    CompositionFeatureExtractor
)


# =====================================================
# SECTION 01: TEST FIXTURE
# =====================================================

@pytest.fixture
def extractor():
    """
    Initialize the production composition extractor.

    The production configuration is used to ensure
    that tests reflect the actual F04 implementation.
    """

    return CompositionFeatureExtractor()


# =====================================================
# SECTION 02: SYNTHETIC IMAGE GENERATOR
# =====================================================

def create_test_image(
    image_type="gradient",
    height=512,
    width=512
):
    """
    Generate synthetic RGB and grayscale images.

    Supported image types:
        gradient: Spatial intensity variation.
        constant: Uniform color.
        texture: Repeated geometric intensity pattern.
    """

    y, x = np.indices((height, width))

    if image_type == "gradient":

        red = (x * 255 // width).astype(np.uint8)

        green = (y * 255 // height).astype(np.uint8)

        blue = (
            (x + y) * 255 // (width + height)
        ).astype(np.uint8)

        rgb = np.stack(
            [red, green, blue],
            axis=2
        )

    elif image_type == "constant":

        rgb = np.full(
            (height, width, 3),
            (120, 160, 200),
            dtype=np.uint8
        )

    elif image_type == "texture":

        pattern = (
            ((x // 16 + y // 16) % 2) * 255
        ).astype(np.uint8)

        rgb = np.stack(
            [pattern, pattern, pattern],
            axis=2
        )

    else:

        raise ValueError(
            f"Unsupported synthetic image type: {image_type}"
        )

    grayscale = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    return rgb, grayscale


# =====================================================
# SECTION 03: VALID-PIXEL MASK GENERATOR
# =====================================================

def create_valid_mask(
    height=512,
    width=512,
    padding_top=64
):
    """
    Generate a binary valid-pixel mask.

    Mask values:
        1 = Original painting content.
        0 = Artificial padding.
    """

    mask = np.ones(
        (height, width),
        dtype=np.uint8
    )

    # Introduce artificial padding at the top.
    mask[:padding_top, :] = 0

    return mask


# =====================================================
# TEST 01: FEATURE VECTOR DIMENSIONS
# =====================================================

def test_feature_vector_dimensions(extractor):
    """Verify that F04 generates exactly 160 features."""

    rgb, grayscale = create_test_image("gradient")

    mask = create_valid_mask()

    features = extractor.extract(
        rgb,
        grayscale,
        mask
    )

    assert features.shape == (160,)


# =====================================================
# TEST 02: FEATURE NAME COUNT
# =====================================================

def test_feature_name_count(extractor):
    """Verify the number of generated feature names."""

    assert len(extractor.feature_names) == 160


# =====================================================
# TEST 03: FEATURE NAME UNIQUENESS
# =====================================================

def test_feature_names_are_unique(extractor):
    """Ensure that every descriptor has a unique name."""

    assert len(set(extractor.feature_names)) == 160


# =====================================================
# TEST 04: FEATURE DATA TYPE
# =====================================================

def test_feature_data_type(extractor):
    """Verify float64 numerical representation."""

    rgb, grayscale = create_test_image("gradient")

    mask = create_valid_mask()

    features = extractor.extract(
        rgb,
        grayscale,
        mask
    )

    assert features.dtype == np.float64


# =====================================================
# TEST 05: FEATURE VALUES ARE FINITE
# =====================================================

def test_feature_values_are_finite(extractor):
    """Ensure that no NaN or infinite values are generated."""

    rgb, grayscale = create_test_image("texture")

    mask = create_valid_mask()

    features = extractor.extract(
        rgb,
        grayscale,
        mask
    )

    assert np.isfinite(features).all()


# =====================================================
# TEST 06: RGB NORMALIZATION
# =====================================================

def test_rgb_statistics_normalization(extractor):
    """Verify that regional RGB statistics remain in [0,1]."""

    rgb, grayscale = create_test_image("gradient")

    mask = create_valid_mask()

    features = extractor.extract(
        rgb,
        grayscale,
        mask
    )

    # RGB mean and standard deviation occupy
    # the first six positions in each region.

    for region in range(16):

        start = region * 10

        rgb_features = features[
            start:start + 6
        ]

        assert np.all(rgb_features >= 0.0)

        assert np.all(rgb_features <= 1.0)


# =====================================================
# TEST 07: BRIGHTNESS NORMALIZATION
# =====================================================

def test_brightness_statistics_normalization(extractor):
    """Verify regional brightness statistics."""

    rgb, grayscale = create_test_image("gradient")

    mask = create_valid_mask()

    features = extractor.extract(
        rgb,
        grayscale,
        mask
    )

    for region in range(16):

        start = region * 10 + 6

        brightness_features = features[
            start:start + 2
        ]

        assert np.all(brightness_features >= 0.0)

        assert np.all(brightness_features <= 1.0)


# =====================================================
# TEST 08: EDGE DENSITY RANGE
# =====================================================

def test_edge_density_range(extractor):
    """Verify that regional edge density remains in [0,1]."""

    rgb, grayscale = create_test_image("texture")

    mask = create_valid_mask()

    features = extractor.extract(
        rgb,
        grayscale,
        mask
    )

    edge_indices = [
        region * 10 + 8
        for region in range(16)
    ]

    edge_features = features[edge_indices]

    assert np.all(edge_features >= 0.0)

    assert np.all(edge_features <= 1.0)


# =====================================================
# TEST 09: VALID-PIXEL RATIO RANGE
# =====================================================

def test_valid_pixel_ratio_range(extractor):
    """Verify regional valid-pixel ratios."""

    rgb, grayscale = create_test_image("gradient")

    mask = create_valid_mask()

    features = extractor.extract(
        rgb,
        grayscale,
        mask
    )

    ratio_indices = [
        region * 10 + 9
        for region in range(16)
    ]

    ratios = features[ratio_indices]

    assert np.all(ratios >= 0.0)

    assert np.all(ratios <= 1.0)


# =====================================================
# TEST 10: CONSTANT IMAGE
# =====================================================

def test_constant_image(extractor):
    """Verify feature extraction from uniform paintings."""

    rgb, grayscale = create_test_image("constant")

    mask = create_valid_mask()

    features = extractor.extract(
        rgb,
        grayscale,
        mask
    )

    assert features.shape == (160,)

    assert np.isfinite(features).all()

    # Uniform RGB values should produce zero
    # standard deviation in regions containing content.

    for region in range(16):

        start = region * 10

        rgb_std = features[
            [start + 1, start + 3, start + 5]
        ]

        if features[start + 9] > 0:

            assert np.allclose(
                rgb_std,
                0.0
            )


# =====================================================
# TEST 11: EMPTY SPATIAL REGION
# =====================================================

def test_empty_spatial_region(extractor):
    """Verify behavior when one grid region has no content."""

    rgb, grayscale = create_test_image("gradient")

    mask = np.ones(
        (512, 512),
        dtype=np.uint8
    )

    # Remove all valid pixels from the top-left region.
    mask[:128, :128] = 0

    features = extractor.extract(
        rgb,
        grayscale,
        mask
    )

    # Region 0 occupies the first ten features.
    region_features = features[:10]

    assert np.allclose(
        region_features[:9],
        0.0
    )

    assert region_features[9] == 0.0


# =====================================================
# TEST 12: PADDING EXCLUSION
# =====================================================

def test_padding_exclusion(extractor):
    """
    Verify that changing artificial padding intensity
    does not affect extracted composition descriptors.

    This also tests whether padding influences Canny
    edge measurements near valid-region boundaries.
    """

    rgb, grayscale = create_test_image("gradient")

    mask = create_valid_mask(
        padding_top=64
    )

    # Original synthetic image.
    original_features = extractor.extract(
        rgb,
        grayscale,
        mask
    )

    # Change only invalid padding pixels.
    modified_rgb = rgb.copy()

    modified_grayscale = grayscale.copy()

    modified_rgb[mask == 0] = 255

    modified_grayscale[mask == 0] = 255

    modified_features = extractor.extract(
        modified_rgb,
        modified_grayscale,
        mask
    )

    assert np.allclose(
        original_features,
        modified_features,
        atol=1e-10
    )


# =====================================================
# TEST 13: INVALID MASK VALUES
# =====================================================

def test_invalid_mask_values(extractor):
    """Reject masks containing values other than zero and one."""

    rgb, grayscale = create_test_image("gradient")

    mask = create_valid_mask()

    mask[100, 100] = 255

    with pytest.raises(ValueError):

        extractor.extract(
            rgb,
            grayscale,
            mask
        )


# =====================================================
# TEST 14: EMPTY MASK
# =====================================================

def test_empty_mask(extractor):
    """Reject masks containing no valid painting pixels."""

    rgb, grayscale = create_test_image("gradient")

    mask = np.zeros(
        (512, 512),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        extractor.extract(
            rgb,
            grayscale,
            mask
        )


# =====================================================
# TEST 15: INVALID IMAGE DIMENSIONS
# =====================================================

def test_invalid_image_dimensions(extractor):
    """Reject images that do not match production resolution."""

    rgb, grayscale = create_test_image(
        "gradient",
        height=256,
        width=256
    )

    mask = np.ones(
        (256, 256),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        extractor.extract(
            rgb,
            grayscale,
            mask
        )


# =====================================================
# TEST 16: MISMATCHED INPUT DIMENSIONS
# =====================================================

def test_mismatched_input_dimensions(extractor):
    """Reject RGB, grayscale and mask dimension mismatches."""

    rgb, grayscale = create_test_image("gradient")

    mask = create_valid_mask()

    # Introduce an incorrect RGB dimension.
    invalid_rgb = rgb[:256, :, :]

    with pytest.raises(ValueError):

        extractor.extract(
            invalid_rgb,
            grayscale,
            mask
        )


# =====================================================
# TEST 17: INVALID INPUT DATA TYPE
# =====================================================

def test_invalid_input_dtype(extractor):
    """Reject image arrays that do not use uint8."""

    rgb, grayscale = create_test_image("gradient")

    mask = create_valid_mask()

    invalid_rgb = rgb.astype(np.float32)

    with pytest.raises(TypeError):

        extractor.extract(
            invalid_rgb,
            grayscale,
            mask
        )


# =====================================================
# TEST 18: FEATURE REPRODUCIBILITY
# =====================================================

def test_feature_reproducibility(extractor):
    """Verify deterministic feature extraction."""

    rgb, grayscale = create_test_image("texture")

    mask = create_valid_mask()

    first = extractor.extract(
        rgb,
        grayscale,
        mask
    )

    second = extractor.extract(
        rgb,
        grayscale,
        mask
    )

    assert np.array_equal(
        first,
        second
    )


# =====================================================
# TEST 19: FEATURE EXTRACTION WITH NAMES
# =====================================================

def test_extract_with_names(extractor):
    """Verify named feature extraction."""

    rgb, grayscale = create_test_image("gradient")

    mask = create_valid_mask()

    named_features = extractor.extract_with_names(
        rgb,
        grayscale,
        mask
    )

    assert len(named_features) == 160

    assert list(named_features.keys()) == (
        extractor.feature_names
    )

    assert np.isfinite(
        list(named_features.values())
    ).all()
