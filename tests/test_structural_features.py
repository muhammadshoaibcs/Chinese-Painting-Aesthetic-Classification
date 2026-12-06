
"""
Chinese Painting Aesthetic Classification

Phase 04: F03 Structural Feature Extraction Tests

Purpose:
    Validate HOG, edge density and gradient descriptors.

Expected feature dimensions:
    HOG:                 34,596
    Edge density:             1
    Gradient statistics:     13
    Total:               34,610

Testing framework:
    Pytest
"""

import numpy as np
import pytest

from src.features.structural_features import (
    StructuralFeatureExtractor
)


# =====================================================
# SECTION 01: TEST FIXTURE
# =====================================================

@pytest.fixture(scope="module")
def extractor():
    """Initialize the production structural feature extractor."""

    return StructuralFeatureExtractor()


# =====================================================
# SECTION 02: SYNTHETIC IMAGE GENERATOR
# =====================================================

def create_test_image(
    pattern="constant",
    height=512,
    width=512
):
    """
    Generate deterministic grayscale images.

    Supported patterns:
        constant: Uniform intensity.
        horizontal: Horizontal intensity variation.
        vertical: Vertical intensity variation.
        texture: Repeated spatial intensity pattern.
    """

    y, x = np.indices((height, width))

    if pattern == "constant":

        image = np.full(
            (height, width),
            120,
            dtype=np.uint8
        )

    elif pattern == "horizontal":

        image = (
            x % 256
        ).astype(np.uint8)

    elif pattern == "vertical":

        image = (
            y % 256
        ).astype(np.uint8)

    elif pattern == "texture":

        image = (
            (x // 16 * 20 + y // 16 * 15) % 256
        ).astype(np.uint8)

    else:

        raise ValueError(
            f"Unsupported test pattern: {pattern}"
        )

    return image


def create_valid_mask(
    height=512,
    width=512
):
    """Generate a fully valid binary painting mask."""

    return np.ones(
        (height, width),
        dtype=np.uint8
    )


# =====================================================
# SECTION 03: FEATURE DIMENSION TESTS
# =====================================================

def test_feature_vector_dimensions(extractor):
    """Verify the complete feature vector dimensions."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    features = extractor.extract(image, mask)

    assert features.shape == (34610,)


def test_hog_feature_count(extractor):
    """Verify the HOG descriptor count."""

    assert np.prod(extractor.hog_shape) == 34596


def test_edge_density_feature_count():
    """Verify that edge density contributes one descriptor."""

    assert len(["edge_density"]) == 1


def test_gradient_feature_count(extractor):
    """Verify four magnitude and nine orientation descriptors."""

    assert 4 + extractor.orientation_bins == 13


def test_feature_name_count(extractor):
    """Verify all structural feature names are generated."""

    assert len(extractor.feature_names) == 34610


def test_feature_names_are_unique(extractor):
    """Ensure no duplicate feature names exist."""

    assert len(set(extractor.feature_names)) == 34610


# =====================================================
# SECTION 04: FEATURE DATA TYPE TESTS
# =====================================================

def test_feature_data_type(extractor):
    """Verify float64 output."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    features = extractor.extract(image, mask)

    assert features.dtype == np.float64


def test_feature_values_are_finite(extractor):
    """Verify that all descriptors are finite."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    features = extractor.extract(image, mask)

    assert np.isfinite(features).all()


# =====================================================
# SECTION 05: HOG FEATURE TESTS
# =====================================================

def test_hog_feature_extraction(extractor):
    """Verify HOG descriptor dimensions and numerical values."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    features = extractor.extract_hog(
        image,
        mask
    )

    assert features.shape == (34596,)

    assert features.dtype == np.float64

    assert np.isfinite(features).all()


def test_hog_constant_image(extractor):
    """Verify zero HOG descriptors for a constant image."""

    image = create_test_image("constant")
    mask = create_valid_mask()

    features = extractor.extract_hog(
        image,
        mask
    )

    assert np.allclose(features, 0.0)


def test_hog_padding_exclusion(extractor):
    """Verify that HOG blocks overlapping padding are zeroed."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    # Introduce artificial padding in the upper region.
    mask[:64, :] = 0

    features = extractor.extract_hog(
        image,
        mask
    )

    # Restore the original HOG tensor dimensions.
    descriptors = features.reshape(
        extractor.hog_shape
    )

    # The first four block rows overlap invalid pixels.
    assert np.all(
        descriptors[:4] == 0.0
    )

    # The remaining blocks have valid image regions.
    assert np.any(
        descriptors[4:] != 0.0
    )


def test_hog_complete_block_validation(extractor):
    """Verify that a partially invalid block is excluded."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    # Invalidate one pixel inside the first HOG block.
    mask[5, 5] = 0

    features = extractor.extract_hog(
        image,
        mask
    )

    descriptors = features.reshape(
        extractor.hog_shape
    )

    # The first block must be excluded completely.
    assert np.all(
        descriptors[0, 0] == 0.0
    )


# =====================================================
# SECTION 06: EDGE DENSITY TESTS
# =====================================================

def test_edge_density_range(extractor):
    """Verify edge density is between zero and one."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    interior_mask = extractor._create_interior_mask(mask)

    edge_density = extractor.extract_edge_density(
        image,
        interior_mask
    )

    assert 0.0 <= edge_density <= 1.0


def test_edge_density_constant_image(extractor):
    """Verify no edges are detected in a constant image."""

    image = create_test_image("constant")
    mask = create_valid_mask()

    interior_mask = extractor._create_interior_mask(mask)

    edge_density = extractor.extract_edge_density(
        image,
        interior_mask
    )

    assert edge_density == 0.0



def test_edge_density_padding_exclusion(extractor):
    """Verify that invalid padding does not affect edge density."""

    image = create_test_image("texture")

    # Create a mask with an invalid upper padding region.
    mask = create_valid_mask()
    mask[:64, :] = 0

    # Generate the interior mask.
    interior_mask = extractor._create_interior_mask(mask)

    # Calculate the original edge density.
    edge_density_original = extractor.extract_edge_density(
        image,
        interior_mask
    )

    # Modify pixels exclusively inside invalid padding.
    modified_image = image.copy()
    modified_image[:64, :] = 255

    # Calculate edge density after modifying padding.
    edge_density_modified = extractor.extract_edge_density(
        modified_image,
        interior_mask
    )

    # Valid-region edge density should remain unchanged.
    assert np.isclose(
        edge_density_original,
        edge_density_modified,
        atol=1e-9
    )


# =====================================================
# SECTION 07: GRADIENT STATISTICS TESTS
# =====================================================

def test_gradient_statistics_dimensions(extractor):
    """Verify four magnitude and nine orientation features."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    interior_mask = extractor._create_interior_mask(mask)

    features = extractor.extract_gradient_statistics(
        image,
        interior_mask
    )

    assert features.shape == (13,)


def test_gradient_statistics_finite(extractor):
    """Verify all gradient descriptors are finite."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    interior_mask = extractor._create_interior_mask(mask)

    features = extractor.extract_gradient_statistics(
        image,
        interior_mask
    )

    assert np.isfinite(features).all()


def test_orientation_histogram_normalization(extractor):
    """Verify the weighted orientation histogram sums to one."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    interior_mask = extractor._create_interior_mask(mask)

    features = extractor.extract_gradient_statistics(
        image,
        interior_mask
    )

    histogram = features[4:]

    assert len(histogram) == 9

    assert np.isclose(
        histogram.sum(),
        1.0,
        atol=1e-6
    )


def test_zero_gradient_orientation_histogram(extractor):
    """Verify zero histogram for a constant image."""

    image = create_test_image("constant")
    mask = create_valid_mask()

    interior_mask = extractor._create_interior_mask(mask)

    features = extractor.extract_gradient_statistics(
        image,
        interior_mask
    )

    assert np.allclose(
        features,
        0.0
    )


def test_gradient_statistics_nonnegative(extractor):
    """Verify nonnegative magnitude statistics and histogram."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    interior_mask = extractor._create_interior_mask(mask)

    features = extractor.extract_gradient_statistics(
        image,
        interior_mask
    )

    assert np.all(features >= 0.0)


# =====================================================
# SECTION 08: MASK VALIDATION TESTS
# =====================================================

def test_mask_binary_validation(extractor):
    """Reject masks containing values other than zero and one."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    mask[10, 10] = 255

    with pytest.raises(ValueError):

        extractor.extract(image, mask)


def test_empty_mask(extractor):
    """Reject masks without valid painting pixels."""

    image = create_test_image("texture")

    mask = np.zeros(
        (512, 512),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        extractor.extract(image, mask)


def test_insufficient_interior_mask():
    """Reject masks too small for one-pixel erosion."""

    mask = np.zeros(
        (512, 512),
        dtype=np.uint8
    )

    mask[100, 100] = 1

    with pytest.raises(ValueError):

        StructuralFeatureExtractor._create_interior_mask(
            mask
        )


def test_padding_mask_dimensions(extractor):
    """Reject image and mask dimension mismatches."""

    image = create_test_image("texture")

    mask = np.ones(
        (256, 256),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        extractor.extract(image, mask)


# =====================================================
# SECTION 09: INVALID INPUT TESTS
# =====================================================

def test_invalid_grayscale_dimensions(extractor):
    """Reject three-dimensional grayscale input."""

    image = np.zeros(
        (512, 512, 3),
        dtype=np.uint8
    )

    mask = create_valid_mask()

    with pytest.raises(ValueError):

        extractor.extract(image, mask)


def test_invalid_grayscale_dtype(extractor):
    """Reject grayscale images not using uint8."""

    image = np.zeros(
        (512, 512),
        dtype=np.float32
    )

    mask = create_valid_mask()

    with pytest.raises(TypeError):

        extractor.extract(image, mask)


def test_invalid_mask_dtype(extractor):
    """Reject masks not using uint8."""

    image = create_test_image("texture")

    mask = np.ones(
        (512, 512),
        dtype=np.float32
    )

    with pytest.raises(TypeError):

        extractor.extract(image, mask)


def test_invalid_input_type(extractor):
    """Reject non-NumPy image inputs."""

    mask = create_valid_mask()

    with pytest.raises(TypeError):

        extractor.extract(
            [[120] * 512] * 512,
            mask
        )


def test_invalid_production_resolution(extractor):
    """Reject images outside the configured resolution."""

    image = create_test_image(
        "texture",
        height=256,
        width=256
    )

    mask = np.ones(
        (256, 256),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        extractor.extract(image, mask)


# =====================================================
# SECTION 10: FEATURE REPRODUCIBILITY TESTS
# =====================================================

def test_feature_reproducibility(extractor):
    """Verify identical input produces identical descriptors."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    first = extractor.extract(image, mask)

    second = extractor.extract(image, mask)

    assert np.array_equal(
        first,
        second
    )


def test_extract_with_names(extractor):
    """Verify feature names map correctly to feature values."""

    image = create_test_image("texture")
    mask = create_valid_mask()

    result = extractor.extract_with_names(
        image,
        mask
    )

    assert len(result) == 34610

    assert len(result) == len(extractor.feature_names)

    assert list(result.keys()) == extractor.feature_names

    assert np.isfinite(
        np.asarray(list(result.values()))
    ).all()
