
"""
Chinese Painting Aesthetic Classification

OOF Misclassification Visual Inspection
----------------------------------------
Generate a contact sheet of representative misclassified
training paintings from the six priority confusion groups.

Uses:
    - Frozen OOF prediction records.
    - Original training preprocessing metadata.
    - Existing preprocessed RGB images.

No model training or dataset modification.
"""

from pathlib import Path

import pandas as pd

from PIL import Image, ImageDraw, ImageFont, ImageOps


# -----------------------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

PREDICTION_PATH = (
    ROOT
    / "outputs/metrics/original_cuc_comparison/details/"
    "EXP_E_NDD_PCA_3__M05_SVM_RBF_oof_predictions.csv"
)

METADATA_PATH = (
    ROOT
    / "datasets/processed/metadata/"
    "train_preprocessing_metadata.csv"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/metrics/original_cuc_comparison/"
    "error_analysis/visual_inspection"
)

OUTPUT_FILE = OUTPUT_DIR / "priority_error_contact_sheet.png"

CSV_OUTPUT = OUTPUT_DIR / "selected_visual_samples.csv"


# -----------------------------------------------------
# 2. CONFIGURATION
# -----------------------------------------------------

PRIORITY_PAIRS = [
    ("Vibrant", "Elegant"),
    ("Vibrant", "Majestic"),
    ("Elegant", "Vibrant"),
    ("Majestic", "Tranquil"),
    ("Tranquil", "Majestic"),
    ("Desolate", "Majestic"),
]

MAX_SAMPLES_PER_FOLD = 1

CARD_WIDTH = 360
CARD_HEIGHT = 330

IMAGE_WIDTH = 320
IMAGE_HEIGHT = 245

COLUMNS = 3


# -----------------------------------------------------
# 3. FONT CONFIGURATION
# -----------------------------------------------------

def load_font(size):
    """Load a suitable system font."""

    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
    ]

    for font_path in candidates:

        if Path(font_path).exists():

            return ImageFont.truetype(
                font_path,
                size=size,
            )

    return ImageFont.load_default()


FONT_TITLE = load_font(17)
FONT_LABEL = load_font(14)
FONT_SMALL = load_font(12)


# -----------------------------------------------------
# 4. LOAD AND VALIDATE DATA
# -----------------------------------------------------

def load_data():

    predictions = pd.read_csv(
        PREDICTION_PATH,
        dtype={"sample_id": str},
    )

    metadata = pd.read_csv(
        METADATA_PATH,
        dtype={"sample_id": str},
    )

    if predictions["sample_id"].duplicated().any():
        raise ValueError("Duplicate OOF sample IDs.")

    if metadata["sample_id"].duplicated().any():
        raise ValueError("Duplicate metadata sample IDs.")

    merged = predictions.merge(
        metadata,
        on="sample_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_metadata"),
    )

    if merged["rgb_path"].isna().any():
        raise ValueError("Missing RGB image paths.")

    if merged["class_name"] .ne(
        merged["class_name_metadata"]
    ).any():

        raise ValueError(
            "Ground-truth label mismatch between sources."
        )

    return merged


# -----------------------------------------------------
# 5. SELECT REPRESENTATIVE ERROR SAMPLES
# -----------------------------------------------------

def select_samples(df):

    selected = []

    for actual, predicted in PRIORITY_PAIRS:

        subset = df[
            (df["class_name"] == actual)
            & (df["predicted_class"] == predicted)
        ].copy()

        # Select one representative from each fold.
        representatives = (
            subset
            .sort_values("sample_id")
            .groupby("validation_fold", sort=True)
            .head(MAX_SAMPLES_PER_FOLD)
        )

        representatives = representatives.copy()

        representatives["error_pair"] = (
            f"{actual} -> {predicted}"
        )

        selected.append(representatives)

        print(
            f"{actual} -> {predicted}: "
            f"{len(representatives)} samples selected"
        )

    result = pd.concat(
        selected,
        ignore_index=True,
    )

    return result


# -----------------------------------------------------
# 6. DRAW IMAGE CARD
# -----------------------------------------------------

def draw_card(canvas, draw, row, position):

    x, y = position

    draw.rectangle(
        [
            x,
            y,
            x + CARD_WIDTH - 8,
            y + CARD_HEIGHT - 8,
        ],
        fill="white",
        outline="#CCCCCC",
        width=2,
    )

    image_path = ROOT / row["rgb_path"]

    if not image_path.exists():

        raise FileNotFoundError(
            f"Missing image: {image_path}"
        )

    with Image.open(image_path) as source:

        image = source.convert("RGB")

        image = ImageOps.contain(
            image,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
        )

    image_x = x + (CARD_WIDTH - image.width) // 2
    image_y = y + 65

    canvas.paste(
        image,
        (image_x, image_y),
    )

    # Sample identifier.
    draw.text(
        (x + 12, y + 10),
        str(row["sample_id"]),
        fill="#222222",
        font=FONT_TITLE,
    )

    # Ground truth and prediction.
    draw.text(
        (x + 12, y + 40),
        f"Actual: {row['class_name']}",
        fill="#187A45",
        font=FONT_LABEL,
    )

    draw.text(
        (x + 185, y + 40),
        f"Predicted: {row['predicted_class']}",
        fill="#B33A3A",
        font=FONT_LABEL,
    )

    # Fold and padding metadata.
    valid_percentage = float(
        row["valid_pixel_percentage"]
    )

    draw.text(
        (x + 12, y + 318 - 8),
        (
            f"Fold: {row['validation_fold']} | "
            f"Valid pixels: {valid_percentage:.1f}%"
        ),
        fill="#444444",
        font=FONT_SMALL,
    )


# -----------------------------------------------------
# 7. GENERATE CONTACT SHEET
# -----------------------------------------------------

def generate_contact_sheet(samples):

    total = len(samples)

    rows = (total + COLUMNS - 1) // COLUMNS

    width = COLUMNS * CARD_WIDTH

    height = 100 + rows * CARD_HEIGHT

    canvas = Image.new(
        "RGB",
        (width, height),
        "#F1F2F4",
    )

    draw = ImageDraw.Draw(canvas)

    draw.text(
        (20, 15),
        "CHINESE PAINTING CLASSIFICATION",
        fill="#222222",
        font=load_font(24),
    )

    draw.text(
        (20, 50),
        "OOF Misclassification Visual Analysis - EXP-E SVM-RBF",
        fill="#555555",
        font=FONT_LABEL,
    )

    for index, (_, row) in enumerate(samples.iterrows()):

        column = index % COLUMNS
        row_index = index // COLUMNS

        x = column * CARD_WIDTH + 4
        y = 90 + row_index * CARD_HEIGHT

        draw_card(
            canvas,
            draw,
            row,
            (x, y),
        )

    canvas.save(
        OUTPUT_FILE,
        format="PNG",
        optimize=True,
    )

    print("\nContact sheet saved:")
    print(OUTPUT_FILE)


# -----------------------------------------------------
# 8. MAIN
# -----------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n========== VISUAL ERROR ANALYSIS ==========")

    data = load_data()

    samples = select_samples(data)

    samples.to_csv(
        CSV_OUTPUT,
        index=False,
    )

    generate_contact_sheet(samples)

    print("\nSelected samples:", len(samples))

    print("Sample inventory:")
    print(CSV_OUTPUT)

    print("\nVISUAL ERROR ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
