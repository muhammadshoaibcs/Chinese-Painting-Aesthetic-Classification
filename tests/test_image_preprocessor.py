
"""
Chinese Painting Aesthetic Classification

Phase 03: Automated Image Preprocessing Tests

Purpose:
    Verify image resizing, padding, color conversion,
    binary masks and invalid input handling.

Testing framework:
    Pytest
"""

# Import scientific and testing libraries.
import cv2
import numpy as np
import pytest
import yaml

# Import Pillow for synthetic test images.
from PIL import Image

# Import our preprocessing implementation.
from src.preprocessing.image_preprocessor import (
    ImagePreprocessor
)


# =====================================================
# SECTION 01: TEST FIXTURE
# =====================================================

@pytest.fixture
def processor(tmp_path):
    """
    Create an isolated 256x256 preprocessing configuration.

    This preserves the original unit test expectations
    independently of the production resolution.
    """

    # Load the current production configuration.
    production = ImagePreprocessor()

    # Copy the preprocessing configuration.
    config = {
        "preprocessing": production.config.copy()
    }

    # Retain the original unit testing resolution.
    config["preprocessing"]["target_width"] = 256
    config["preprocessing"]["target_height"] = 256

    # Create an isolated temporary configuration file.
    config_path = tmp_path / "test_config.yaml"

    # Save the temporary configuration.
    with config_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        yaml.safe_dump(config, file)

    # Initialize the isolated preprocessing instance.
    return ImagePreprocessor(config_path)


# =====================================================
# SECTION 02: SYNTHETIC IMAGE GENERATOR
# =====================================================

def create_test_image(
    width,
    height,
    color=(120, 160, 200)
):
    """Generate a synthetic RGB image for testing."""

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    # Assign a constant RGB color.
    image[:, :] = color

    return image


# =====================================================
# TEST 01: LANDSCAPE IMAGE
# =====================================================

def test_landscape_resize(processor):
    """Verify aspect ratio for a horizontal painting."""

    image = create_test_image(800, 400)

    resized, metadata = processor.resize_image(image)

    assert resized.shape == (128, 256, 3)

    assert metadata["resized_width"] == 256

    assert metadata["resized_height"] == 128


# =====================================================
# TEST 02: PORTRAIT IMAGE
# =====================================================

def test_portrait_resize(processor):
    """Verify aspect ratio for a vertical painting."""

    image = create_test_image(400, 800)

    resized, metadata = processor.resize_image(image)

    assert resized.shape == (256, 128, 3)

    assert metadata["resized_width"] == 128

    assert metadata["resized_height"] == 256


# =====================================================
# TEST 03: SQUARE IMAGE
# =====================================================

def test_square_image(processor):
    """Verify that square images require no padding."""

    image = create_test_image(500, 500)

    resized, _ = processor.resize_image(image)

    canvas, mask, metadata = processor.pad_image(
        resized
    )

    assert canvas.shape == (256, 256, 3)

    assert np.all(mask == 1)

    assert metadata["padding_pixels"] == 0

    assert metadata["valid_pixels"] == 65536


# =====================================================
# TEST 04: SMALL IMAGE UPSAMPLING
# =====================================================

def test_small_image_upsampling(processor):
    """Verify correct resizing of a small image."""

    image = create_test_image(64, 32)

    resized, metadata = processor.resize_image(image)

    assert resized.shape == (128, 256, 3)

    assert metadata["scale_factor"] == 4.0


# =====================================================
# TEST 05: EXTREME ASPECT RATIO
# =====================================================

def test_extreme_aspect_ratio(processor):
    """Ensure resized dimensions never become zero."""

    image = create_test_image(10, 3000)

    resized, _ = processor.resize_image(image)

    assert resized.shape[0] == 256

    assert resized.shape[1] >= 1


# =====================================================
# TEST 06: CENTERED PADDING
# =====================================================

def test_centered_padding(processor):
    """Verify symmetric padding for landscape images."""

    image = create_test_image(256, 128)

    canvas, mask, metadata = processor.pad_image(image)

    assert metadata["padding_top"] == 64

    assert metadata["padding_bottom"] == 64

    assert metadata["padding_left"] == 0

    assert metadata["padding_right"] == 0

    assert np.all(canvas[:64] == 0)

    assert np.all(canvas[192:] == 0)

    assert np.all(mask[64:192] == 1)


# =====================================================
# TEST 07: ODD PADDING DIMENSIONS
# =====================================================

def test_odd_padding(processor):
    """Verify correct handling of odd padding sizes."""

    image = create_test_image(256, 173)

    _, mask, metadata = processor.pad_image(image)

    assert metadata["padding_top"] == 41

    assert metadata["padding_bottom"] == 42

    assert int(mask.sum()) == 256 * 173


# =====================================================
# TEST 08: BINARY MASK INTEGRITY
# =====================================================

def test_binary_mask(processor):
    """Verify that masks contain only zero and one."""

    image = create_test_image(128, 256)

    _, mask, metadata = processor.pad_image(image)

    assert set(np.unique(mask)) == {0, 1}

    assert mask.dtype == np.uint8

    assert int(mask.sum()) == metadata["valid_pixels"]

    assert (
        metadata["valid_pixels"]
        + metadata["padding_pixels"]
        == 65536
    )


# =====================================================
# TEST 09: VALID PIXEL PRESERVATION
# =====================================================

def test_valid_pixel_preservation(processor):
    """Ensure padding does not modify painting pixels."""

    image = create_test_image(128, 256)

    canvas, mask, _ = processor.pad_image(image)

    # Extract valid painting pixels.
    valid_pixels = canvas[mask == 1]

    assert np.array_equal(
        valid_pixels,
        image.reshape(-1, 3)
    )


# =====================================================
# TEST 10: RGB AND HSV CONVERSION
# =====================================================

def test_hsv_conversion(processor):
    """Verify HSV conversion using a known RGB color."""

    # Pure red in RGB format.
    image = create_test_image(
        256, 256, color=(255, 0, 0)
    )

    result = processor.convert_color_spaces(image)

    # OpenCV HSV representation of pure red.
    assert np.all(result["hsv"][:, :, 0] == 0)

    assert np.all(result["hsv"][:, :, 1] == 255)

    assert np.all(result["hsv"][:, :, 2] == 255


    )


# =====================================================
# TEST 11: GRAYSCALE CONVERSION
# =====================================================

def test_grayscale_conversion(processor):
    """Verify grayscale intensity conversion."""

    image = create_test_image(
        256, 256, color=(255, 0, 0)
    )

    result = processor.convert_color_spaces(image)

    # OpenCV converts pure red to grayscale intensity 76.
    assert np.all(result["grayscale"] == 76)

    assert result["grayscale"].shape == (256, 256)


# =====================================================
# TEST 12: COMPLETE PREPROCESSING PIPELINE
# =====================================================

def test_complete_pipeline(processor, tmp_path):
    """Verify preprocessing from a saved image file."""

    image = create_test_image(800, 543)

    image_path = tmp_path / "test_painting.png"

    # Save a lossless synthetic painting.
    Image.fromarray(image).save(image_path)

    result = processor.preprocess_image(image_path)

    assert result["rgb"].shape == (256, 256, 3)

    assert result["hsv"].shape == (256, 256, 3)

    assert result["grayscale"].shape == (256, 256)

    assert result["mask"].shape == (256, 256)

    assert result["metadata"]["valid_pixels"] == 44544

    assert result["metadata"]["padding_pixels"] == 20992


# =====================================================
# TEST 13: MISSING IMAGE HANDLING
# =====================================================

def test_missing_image(processor, tmp_path):
    """Verify that missing images raise an exception."""

    missing_path = tmp_path / "missing.png"

    with pytest.raises(FileNotFoundError):

        processor.load_image(missing_path)


# =====================================================
# TEST 14: UNICODE FILE PATH
# =====================================================

def test_unicode_filename(processor, tmp_path):
    """Verify support for Chinese image filenames."""

    image = create_test_image(100, 200)

    image_path = tmp_path / "中国画测试.png"

    Image.fromarray(image).save(image_path)

    result = processor.preprocess_image(image_path)

    assert result["rgb"].shape == (256, 256, 3)


# =====================================================
# TEST 15: CORRUPTED IMAGE HANDLING
# =====================================================

def test_corrupted_image(processor, tmp_path):
    """Verify that invalid image contents are rejected."""

    image_path = tmp_path / "corrupted.png"

    image_path.write_bytes(b"invalid image data")

    with pytest.raises(OSError):

        processor.load_image(image_path)


# =====================================================
# TEST 16: EXIF ORIENTATION CORRECTION
# =====================================================

def test_exif_orientation(processor, tmp_path):
    """Verify that EXIF rotation is applied correctly."""

    image = Image.new("RGB", (100, 200))

    exif = image.getexif()

    # EXIF orientation 6 represents a 90-degree rotation.
    exif[274] = 6

    image_path = tmp_path / "rotated.jpg"

    image.save(image_path, exif=exif)

    loaded = processor.load_image(image_path)

    assert loaded.shape == (100, 200, 3)
# =====================================================
# TEST 17: FINAL PRODUCTION RESOLUTION
# =====================================================

def test_production_resolution():
    """Verify the selected PRE-03 configuration."""

    processor = ImagePreprocessor()

    assert processor.target_width == 512

    assert processor.target_height == 512

    assert processor.padding_value == 0


# =====================================================
# TEST 18: PRODUCTION PREPROCESSING PIPELINE
# =====================================================

def test_production_pipeline(tmp_path):
    """Verify the complete 512x512 pipeline."""

    processor = ImagePreprocessor()

    # Generate a synthetic landscape painting.
    image = create_test_image(800, 400)

    image_path = tmp_path / "production_test.png"

    Image.fromarray(image).save(image_path)

    # Execute production preprocessing.
    result = processor.preprocess_image(image_path)

    # Verify output dimensions.
    assert result["rgb"].shape == (512, 512, 3)

    assert result["hsv"].shape == (512, 512, 3)

    assert result["grayscale"].shape == (512, 512)

    assert result["mask"].shape == (512, 512)

    # Verify resized painting dimensions.
    metadata = result["metadata"]

    assert metadata["resized_width"] == 512

    assert metadata["resized_height"] == 256

    # Verify centered padding.
    assert metadata["padding_top"] == 128

    assert metadata["padding_bottom"] == 128

    # Verify valid-pixel calculations.
    assert metadata["valid_pixels"] == 131072

    assert metadata["padding_pixels"] == 131072

    assert metadata["valid_pixel_percentage"] == 50.0


# =====================================================
# TEST 19: PRODUCTION MEMORY REQUIREMENTS
# =====================================================

def test_production_memory(tmp_path):
    """Verify the returned image array memory."""

    processor = ImagePreprocessor()

    image = create_test_image(800, 400)

    image_path = tmp_path / "memory_test.png"

    Image.fromarray(image).save(image_path)

    result = processor.preprocess_image(image_path)

    # Calculate total returned array memory.
    memory_bytes = sum(
        result[key].nbytes
        for key in [
            "rgb",
            "hsv",
            "grayscale",
            "mask"
        ]
    )

    # Expected memory: 512 x 512 x 8 bytes.
    assert memory_bytes == 2097152

    # Convert bytes into MiB.
    memory_mib = memory_bytes / (1024 ** 2)

    assert memory_mib == 2.0