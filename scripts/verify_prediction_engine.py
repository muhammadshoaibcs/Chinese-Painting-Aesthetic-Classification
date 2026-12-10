
"""
Verify the final prediction engine against frozen test features.
"""

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.predictor import PaintingPredictor

from src.features import extract_color_dataset
from src.features import extract_texture_dataset
from src.features import extract_composition_dataset
from src.features import extract_structural_dataset


predictor = PaintingPredictor()

metadata = pd.read_csv(
    ROOT / "datasets/processed/metadata/"
    "test_preprocessing_metadata.csv",
    dtype={"sample_id": str}
)

reference = pd.read_csv(
    ROOT / "outputs/features/fused/"
    "test_fused_features.csv",
    dtype={"sample_id": str}
).set_index("sample_id")

# Select one test image from each aesthetic class.
samples = metadata.groupby(
    "class_name", sort=True
).head(1)

print("\n========== PREDICTION ENGINE VERIFICATION ==========")

for _, row in samples.iterrows():

    sample_id = row["sample_id"]

    rgb, hsv, color_mask = (
        extract_color_dataset.load_preprocessed_images(row)
    )

    gray, texture_mask = (
        extract_texture_dataset.load_preprocessed_images(row)
    )

    comp_rgb, comp_gray, comp_mask = (
        extract_composition_dataset.load_preprocessed_images(row)
    )

    structural_gray, structural_mask = (
        extract_structural_dataset.load_preprocessed_images(row)
    )

    # Verify all extractors use equivalent image arrays.
    np.testing.assert_array_equal(rgb, comp_rgb)
    np.testing.assert_array_equal(gray, comp_gray)
    np.testing.assert_array_equal(gray, structural_gray)
    np.testing.assert_array_equal(color_mask, texture_mask)
    np.testing.assert_array_equal(color_mask, comp_mask)
    np.testing.assert_array_equal(color_mask, structural_mask)

    # Generate the new feature vector.
    actual = predictor.extract_features(
        rgb, hsv, gray, color_mask
    )

    expected = reference.loc[
        [sample_id], predictor.feature_names
    ].astype(float)

    difference = np.max(np.abs(
        actual.to_numpy() - expected.to_numpy()
    ))

    np.testing.assert_allclose(
        actual.to_numpy(),
        expected.to_numpy(),
        rtol=1e-8,
        atol=1e-8
    )

    print("\nSample:", sample_id)
    print("Ground truth:", row["class_name"])
    print("Feature dimensions:", actual.shape)
    print("Maximum feature difference:", difference)
    print("Feature consistency: PASSED")

    for model_name in predictor.models:

        result = predictor.predict_features(
            actual, model_name
        )

        reference_result = predictor.predict_features(
            expected, model_name
        )

        assert (
            result["predicted_class"]
            == reference_result["predicted_class"]
        )

        print(json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ))

print("\nALL FIVE SAMPLES VERIFIED SUCCESSFULLY.")
