
"""
Chinese Painting Aesthetic Classification

Phase 04: Automated Texture Feature Tests (F02)

Purpose:
    Validate GLCM and LBP extraction, histogram
    normalization, padding exclusion and invalid inputs.

Testing framework:
    Pytest
"""

import numpy as np
import pytest

from src.features.texture_features import TextureFeatureExtractor


# =====================================================
# SECTION 01: TEST FIXTURE
# =====================================================

@pytest.fixture
def extractor():
    """Initialize the production texture feature extractor."""

    return TextureFeatureExtractor(
        "configs/feature_config.yaml"
    )


# =====================================================
# SECTION 02: SYNTHETIC IMAGE GENERATOR
# =====================================================

def create_grayscale_image(
    height=512,
    width=512,
    intensity=128
):
    """Generate a constant grayscale image."""

    return np.full(
        (height, width),
        intensity,
        dtype=np.uint8
    )


def create_texture_image(
    height=512,
    width=512
):
    """Generate a deterministic synthetic texture image."""

    y, x = np.indices((height, width))

    image = (
        (x // 16 * 20 + y // 16 * 15) % 256
    ).astype(np.uint8)

    return image


def create_mask(height=512, width=512):
    """Generate a fully valid binary mask."""

    return np.ones(
        (height, width),
        dtype=np.uint8
    )


# =====================================================
# TEST 01: FEATURE VECTOR DIMENSIONS
# =====================================================

def test_feature_vector_dimensions(extractor):
    """Verify the expected 70-dimensional output."""

    grayscale = create_texture_image()
    mask = create_mask()

    features = extractor.extract(
        grayscale,
        mask
    )

    assert features.shape == (70,)

    assert len(extractor.feature_names) == 70


# =====================================================
# TEST 02: FEATURE DATA TYPE
# =====================================================

def test_feature_data_type(extractor):
    """Verify float64 feature representation."""

    grayscale = create_texture_image()
    mask = create_mask()

    features = extractor.extract(
        grayscale,
        mask
    )

    assert features.dtype == np.float64


# =====================================================
# TEST 03: GLCM FEATURE COUNT
# =====================================================

def test_glcm_feature_count(extractor):
    """Verify 60 GLCM descriptors."""

    grayscale = create_texture_image()
    mask = create_mask()

    features = extractor.extract(
        grayscale,
        mask
    )

    glcm_features = features[:60]

    assert glcm_features.shape == (60,)


# =====================================================
# TEST 04: LBP FEATURE COUNT
# =====================================================

def test_lbp_feature_count(extractor):
    """Verify 10 LBP histogram descriptors."""

    grayscale = create_texture_image()
    mask = create_mask()

    features = extractor.extract(
        grayscale,
        mask
    )

    lbp_features = features[60:]

    assert lbp_features.shape == (10,)


# =====================================================
# TEST 05: LBP HISTOGRAM NORMALIZATION
# =====================================================

def test_lbp_histogram_normalization(extractor):
    """Verify that the LBP histogram sums to one."""

    grayscale = create_texture_image()
    mask = create_mask()

    features = extractor.extract(
        grayscale,
        mask
    )

    lbp_histogram = features[60:]

    assert np.isclose(
        lbp_histogram.sum(),
        1.0
    )

    assert np.all(lbp_histogram >= 0)


# =====================================================
# TEST 06: CONSTANT IMAGE GLCM BEHAVIOR
# =====================================================

def test_constant_image_glcm(extractor):
    """Verify expected GLCM behavior for constant images."""

    grayscale = create_grayscale_image(
        intensity=128
    )

    mask = create_mask()

    features = extractor.extract(
        grayscale,
        mask
    )

    glcm_features = features[:60].reshape(
        3, 4, 5
    )

    # Every valid pixel pair has identical intensity.
    for distance_index in range(3):

        for angle_index in range(4):

            properties = glcm_features[
                distance_index,
                angle_index
            ]

            # Contrast must be zero.
            assert np.isclose(
                properties[0],
                0.0
            )

            # Dissimilarity must be zero.
            assert np.isclose(
                properties[1],
                0.0
            )

            # Homogeneity must be one.
            assert np.isclose(
                properties[2],
                1.0
            )

            # Energy must be one.
            assert np.isclose(
                properties[3],
                1.0
            )

            # Correlation must be finite.
            assert np.isfinite(
                properties[4]
            )


# =====================================================
# TEST 07: PADDING EXCLUSION
# =====================================================

def test_padding_exclusion(extractor):
    """
    Verify that artificial padding does not influence
    extracted texture descriptors.
    """

    grayscale = create_texture_image()

    mask = create_mask()

    # Mark upper 80 rows as artificial padding.
    mask[:80, :] = 0

    # Extract the original feature vector.
    features = extractor.extract(
        grayscale,
        mask
    )

    # Change only the artificial padding pixels.
    modified_grayscale = grayscale.copy()

    modified_grayscale[:80, :] = 255

    # Extract the modified feature vector.
    modified_features = extractor.extract(
        modified_grayscale,
        mask
    )

    # Both feature vectors must be identical.
    assert np.allclose(
        features,
        modified_features
    )


# =====================================================
# TEST 08: BINARY MASK VALIDATION
# =====================================================

def test_invalid_mask_values(extractor):
    """Reject masks containing values other than zero and one."""

    grayscale = create_texture_image()

    mask = create_mask()

    mask[0, 0] = 255

    with pytest.raises(ValueError):

        extractor.extract(
            grayscale,
            mask
        )


# =====================================================
# TEST 09: EMPTY MASK
# =====================================================

def test_empty_mask(extractor):
    """Reject masks without valid painting pixels."""

    grayscale = create_texture_image()

    mask = np.zeros(
        (512, 512),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        extractor.extract(
            grayscale,
            mask
        )


# =====================================================
# TEST 10: INVALID GRAYSCALE DIMENSIONS
# =====================================================

def test_invalid_grayscale_dimensions(extractor):
    """Reject grayscale images with incorrect dimensions."""

    grayscale = np.zeros(
        (512, 512, 3),
        dtype=np.uint8
    )

    mask = create_mask()

    with pytest.raises(ValueError):

        extractor.extract(
            grayscale,
            mask
        )


# =====================================================
# TEST 11: MASK DIMENSION MISMATCH
# =====================================================

def test_mask_dimension_mismatch(extractor):
    """Reject masks with incorrect dimensions."""

    grayscale = create_texture_image()

    mask = np.ones(
        (256, 256),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        extractor.extract(
            grayscale,
            mask
        )


# =====================================================
# TEST 12: INVALID DATA TYPE
# =====================================================

def test_invalid_grayscale_dtype(extractor):
    """Reject grayscale images that do not use uint8."""

    grayscale = np.zeros(
        (512, 512),
        dtype=np.float32
    )

    mask = create_mask()

    with pytest.raises(TypeError):

        extractor.extract(
            grayscale,
            mask
        )


# =====================================================
# TEST 13: NUMERICAL FINITENESS
# =====================================================

def test_feature_values_are_finite(extractor):
    """Verify that all texture descriptors are finite."""

    grayscale = create_texture_image()

    mask = create_mask()

    features = extractor.extract(
        grayscale,
        mask
    )

    assert np.isfinite(features).all()


# =====================================================
# TEST 14: FEATURE NAME INTEGRITY
# =====================================================

def test_feature_names(extractor):
    """Verify unique and correctly structured feature names."""

    names = extractor.feature_names

    assert len(names) == 70

    assert len(set(names)) == 70

    assert names[0] == "glcm_d1_a0_contrast"

    assert names[1] == "glcm_d1_a0_dissimilarity"

    assert names[-1] == "lbp_uniform_hist_09"


# =====================================================
# TEST 15: NAMED FEATURE EXTRACTION
# =====================================================

def test_extract_with_names(extractor):
    """Verify dictionary-based texture feature extraction."""

    grayscale = create_texture_image()

    mask = create_mask()

    result = extractor.extract_with_names(
        grayscale,
        mask
    )

    assert len(result) == 70

    assert "glcm_d1_a0_contrast" in result

    assert "lbp_uniform_hist_00" in result

    assert all(
        np.isfinite(value)
        for value in result.values()
    )


# =====================================================
# TEST 16: REPRODUCIBILITY
# =====================================================

def test_feature_reproducibility(extractor):
    """Verify identical inputs produce identical features."""

    grayscale = create_texture_image()

    mask = create_mask()

    first = extractor.extract(
        grayscale,
        mask
    )

    second = extractor.extract(
        grayscale,
        mask
    )

    assert np.array_equal(
        first,
        second
    )
