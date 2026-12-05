
"""
Chinese Painting Aesthetic Classification

Phase 03: Digital Image Preprocessing

Purpose:
    Standardize traditional Chinese paintings while
    preserving their original aesthetic characteristics.

Processing operations:
    1. Image loading and validation
    2. Aspect-ratio-preserving resizing
    3. Centered padding
    4. Valid-pixel mask generation
    5. RGB, HSV and grayscale conversion
    6. Processing metadata generation
"""

# Import standard Python libraries.
from pathlib import Path

# Import image processing libraries.
import cv2
import numpy as np
import yaml

# Import Pillow for reliable image loading.
from PIL import Image, ImageOps


# =====================================================
# SECTION 01: PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


# =====================================================
# SECTION 02: IMAGE PREPROCESSOR CLASS
# =====================================================

class ImagePreprocessor:
    """
    Reusable preprocessing pipeline for Chinese paintings.

    The pipeline preserves image proportions and generates
    a binary mask to distinguish painting pixels from
    artificial padding pixels.
    """

    def __init__(self, config_path=CONFIG_PATH):
        """Initialize the preprocessing configuration."""

        # Load the YAML configuration file.
        with open(
            config_path,
            "r",
            encoding="utf-8"
        ) as file:

            config = yaml.safe_load(file)

        # Extract preprocessing parameters.
        self.config = config["preprocessing"]

        self.target_width = int(
            self.config["target_width"]
        )

        self.target_height = int(
            self.config["target_height"]
        )

        self.padding_value = int(
            self.config["padding_value"]
        )

        # Map configuration names to OpenCV constants.
        interpolation_methods = {
            "INTER_AREA": cv2.INTER_AREA,
            "INTER_LINEAR": cv2.INTER_LINEAR,
            "INTER_CUBIC": cv2.INTER_CUBIC,
            "INTER_LANCZOS4": cv2.INTER_LANCZOS4,
            "INTER_NEAREST": cv2.INTER_NEAREST,
        }

        self.downsampling = interpolation_methods[
            self.config["downsampling_interpolation"]
        ]

        self.upsampling = interpolation_methods[
            self.config["upsampling_interpolation"]
        ]

        # Validate configuration parameters.
        if self.target_width <= 0 or self.target_height <= 0:
            raise ValueError("Invalid target dimensions.")

        if not 0 <= self.padding_value <= 255:
            raise ValueError("Invalid padding value.")

        # Reject unsupported configurations explicitly.
        required_settings = {
            "preserve_aspect_ratio": True,
            "padding_mode": "constant",
            "padding_position": "center",
            "generate_mask": True,
            "histogram_equalization": False,
            "contrast_enhancement": False,
            "noise_removal": False,
            "output_format": "png",
        }

        for key, expected in required_settings.items():

            if self.config.get(key) != expected:

                raise ValueError(
                    f"Unsupported configuration: {key}"
                )

        if set(self.config["color_spaces"]) != {
            "RGB", "HSV", "GRAYSCALE"
        }:
            raise ValueError("Unsupported color spaces.")


    # =================================================
    # SECTION 03: IMAGE LOADING
    # =================================================

    def load_image(self, image_path):
        """
        Load an original painting as an RGB NumPy array.

        Pillow supports Unicode filenames and directories.
        """

        image_path = Path(image_path)

        # Verify that the image exists.
        if not image_path.is_file():

            raise FileNotFoundError(image_path)

        # Open and convert the original painting.
        with Image.open(image_path) as image:

            # Correct orientation using EXIF metadata.
            image = ImageOps.exif_transpose(image)

            # Standardize to three RGB channels.
            image = image.convert("RGB")

            # Convert to an independent NumPy array.
            rgb_image = np.array(
                image,
                dtype=np.uint8
            )

        # Validate the loaded image.
        if (
            rgb_image.ndim != 3
            or rgb_image.shape[2] != 3
            or rgb_image.size == 0
        ):

            raise ValueError("Invalid RGB image.")

        return rgb_image


    # =================================================
    # SECTION 04: ASPECT-RATIO-PRESERVING RESIZING
    # =================================================

    def resize_image(self, image):
        """
        Resize an image without stretching its content.

        The longest constrained dimension fits inside
        the configured target canvas.
        """

        # Extract original image dimensions.
        original_height, original_width = image.shape[:2]

        # Calculate the aspect-ratio-preserving scale.
        scale = min(
            self.target_width / original_width,
            self.target_height / original_height
        )

        # Calculate resized image dimensions.
        new_width = max(
            1,
            min(
                self.target_width,
                round(original_width * scale)
            )
        )

        new_height = max(
            1,
            min(
                self.target_height,
                round(original_height * scale)
            )
        )

        # Select the appropriate interpolation method.
        if scale < 1:

            interpolation = self.downsampling

        else:

            interpolation = self.upsampling

        # Resize the original painting.
        resized = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=interpolation
        )

        # Record resizing information.
        resize_metadata = {
            "original_width": original_width,
            "original_height": original_height,
            "resized_width": new_width,
            "resized_height": new_height,
            "scale_factor": float(scale),
            "original_aspect_ratio": (
                original_width / original_height
            ),
            "resized_aspect_ratio": (
                new_width / new_height
            ),
        }

        return resized, resize_metadata


    # =================================================
    # SECTION 05: CENTERED PADDING AND MASK GENERATION
    # =================================================

    def pad_image(self, image):
        """
        Place the resized painting on a standard canvas.

        Mask value 1 represents original painting content.
        Mask value 0 represents artificial padding.
        """

        height, width = image.shape[:2]

        # Calculate the required padding.
        vertical_padding = self.target_height - height

        horizontal_padding = self.target_width - width

        if vertical_padding < 0 or horizontal_padding < 0:

            raise ValueError("Image exceeds target canvas.")

        # Divide padding between opposite boundaries.
        top = vertical_padding // 2

        bottom = vertical_padding - top

        left = horizontal_padding // 2

        right = horizontal_padding - left

        # Create a standardized RGB canvas.
        canvas = np.full(
            (
                self.target_height,
                self.target_width,
                3
            ),
            self.padding_value,
            dtype=np.uint8
        )

        # Insert the resized painting into the canvas.
        canvas[
            top:top + height,
            left:left + width
        ] = image

        # Initialize a binary valid-pixel mask.
        mask = np.zeros(
            (
                self.target_height,
                self.target_width
            ),
            dtype=np.uint8
        )

        # Mark valid painting pixels.
        mask[
            top:top + height,
            left:left + width
        ] = 1

        # Calculate valid and padding pixel statistics.
        valid_pixels = int(mask.sum())

        total_pixels = int(mask.size)

        padding_pixels = total_pixels - valid_pixels

        # Record padding information.
        padding_metadata = {
            "padding_top": top,
            "padding_bottom": bottom,
            "padding_left": left,
            "padding_right": right,
            "valid_pixels": valid_pixels,
            "padding_pixels": padding_pixels,
            "valid_pixel_percentage": (
                valid_pixels / total_pixels * 100
            ),
            "padding_percentage": (
                padding_pixels / total_pixels * 100
            ),
        }

        return canvas, mask, padding_metadata


    # =================================================
    # SECTION 06: COLOR SPACE CONVERSION
    # =================================================

    def convert_color_spaces(self, rgb_image):
        """
        Generate RGB, HSV and grayscale representations.

        RGB:
            Color distribution and color statistics.

        HSV:
            Hue, saturation and brightness features.

        Grayscale:
            Texture, edge and shape analysis.
        """

        # Convert RGB into HSV color space.
        hsv_image = cv2.cvtColor(
            rgb_image,
            cv2.COLOR_RGB2HSV
        )

        # Convert RGB into grayscale.
        grayscale_image = cv2.cvtColor(
            rgb_image,
            cv2.COLOR_RGB2GRAY
        )

        return {
            "rgb": rgb_image,
            "hsv": hsv_image,
            "grayscale": grayscale_image,
        }


    # =================================================
    # SECTION 07: PREPROCESSING VALIDATION
    # =================================================

    def validate_result(self, images, mask):
        """Validate standardized preprocessing outputs."""

        expected_rgb_shape = (
            self.target_height,
            self.target_width,
            3
        )

        expected_gray_shape = (
            self.target_height,
            self.target_width
        )

        # Verify output dimensions.
        assert images["rgb"].shape == expected_rgb_shape

        assert images["hsv"].shape == expected_rgb_shape

        assert (
            images["grayscale"].shape
            == expected_gray_shape
        )

        assert mask.shape == expected_gray_shape

        # Verify image data types.
        for image in images.values():

            assert image.dtype == np.uint8

        assert mask.dtype == np.uint8

        # Verify that the mask contains binary values.
        assert np.isin(mask, [0, 1]).all()

        # Verify that valid painting pixels exist.
        assert mask.sum() > 0

        # Verify that padding pixels have the correct value.
        assert np.all(
            images["rgb"][mask == 0]
            == self.padding_value
        )


    # =================================================
    # SECTION 08: COMPLETE PREPROCESSING PIPELINE
    # =================================================

    def preprocess_image(self, image_path):
        """
        Execute the complete preprocessing pipeline.

        Returns:
            RGB image
            HSV image
            Grayscale image
            Valid-pixel mask
            Processing metadata
        """

        # Load the original painting.
        original = self.load_image(image_path)

        # Resize while preserving aspect ratio.
        resized, resize_metadata = self.resize_image(
            original
        )

        # Standardize dimensions and generate mask.
        canvas, mask, padding_metadata = self.pad_image(
            resized
        )

        # Generate required color representations.
        images = self.convert_color_spaces(canvas)

        # Validate preprocessing outputs.
        self.validate_result(images, mask)

        # Combine processing metadata.
        metadata = {
            **resize_metadata,
            **padding_metadata,
            "target_width": self.target_width,
            "target_height": self.target_height,
        }

        # Return all preprocessing results.
        return {
            **images,
            "mask": mask,
            "metadata": metadata,
        }
