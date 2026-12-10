
"""
Chinese Painting Aesthetic Classification

Flask application routes.
"""

from flask import (
    Blueprint,
    render_template,
    request,
    current_app
)

from werkzeug.utils import secure_filename

from pathlib import Path
import base64
import csv
import tempfile
import time
import uuid

from app.ood_detector import PaintingOODDetector

from src.models.predictor import PaintingPredictor
from src.preprocessing.image_preprocessor import ImagePreprocessor


# =====================================================
# SECTION 01: APPLICATION CONFIGURATION
# =====================================================

main = Blueprint("main", __name__)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs"

CLASSIFIED_DIR = OUTPUT_DIR / "classified"

PREDICTION_DIR = OUTPUT_DIR / "predictions"

HISTORY_FILE = (
    PREDICTION_DIR / "predictions.csv"
)

ALLOWED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png"
}

CLASS_NAMES = {
    "Desolate": "荒寒美",
    "Elegant": "清雅美",
    "Majestic": "气势美",
    "Tranquil": "清幽美",
    "Vibrant": "生机美",
}

MODEL_LABELS = {
    "LOGISTIC_REGRESSION": "Logistic Regression",
    "RANDOM_FOREST": "Random Forest",
    "SVM_RBF": "SVM (RBF)",
}


# =====================================================
# SECTION 02: INITIALIZE EXISTING MODELS
# =====================================================

# Load once when Flask starts.
predictor = PaintingPredictor()

preprocessor = ImagePreprocessor()

# Initialize the additional OOD screening component.
ood_detector = PaintingOODDetector(
    percentile=99.0
)


# =====================================================
# SECTION 02A: VALIDATE MODEL COMPATIBILITY
# =====================================================

# Validate structural feature ordering.
if (
    list(ood_detector.feature_columns)
    != list(predictor.structural_columns)
):
    raise ValueError(
        "OOD and predictor structural feature ordering mismatch."
    )


# Validate original HOG feature ordering.
if (
    list(ood_detector.hog_indices)
    != list(predictor.hog_indices)
):
    raise ValueError(
        "OOD and predictor HOG feature ordering mismatch."
    )


# Validate PCA dimensions and transformation parameters.
pca_matches = (
    predictor.pca.n_components_
    == ood_detector.pca.n_components_

    and predictor.pca.n_features_in_
    == ood_detector.pca.n_features_in_

    and predictor.pca.whiten
    == ood_detector.pca.whiten

    and (
        predictor.pca.components_
        == ood_detector.pca.components_
    ).all()

    and (
        predictor.pca.mean_
        == ood_detector.pca.mean_
    ).all()

    and (
        predictor.pca.explained_variance_
        == ood_detector.pca.explained_variance_
    ).all()
)

if not pca_matches:
    raise ValueError(
        "OOD and predictor PCA transformations do not match."
    )


print("OOD-predictor structural compatibility: PASSED")
print("OOD-predictor HOG ordering: PASSED")
print("OOD-predictor PCA transformation: PASSED")


# =====================================================
# SECTION 03: FILE VALIDATION
# =====================================================

def allowed_file(filename):
    """Validate uploaded image extensions."""

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# =====================================================
# SECTION 04: IMAGE PREVIEW
# =====================================================

def generate_image_preview(image_path, extension):
    """Convert the uploaded image into a browser preview."""

    image_bytes = Path(image_path).read_bytes()

    mime_type = (
        "image/jpeg"
        if extension in {"jpg", "jpeg"}
        else "image/png"
    )

    encoded = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    return (
        f"data:{mime_type};base64,{encoded}"
    )


# =====================================================
# SECTION 05: SAVE ACCEPTED PREDICTIONS
# =====================================================

def save_prediction(
    result,
    source_path,
    original_filename
):
    """
    Save the original image into its predicted class folder
    and append its prediction record to CSV.
    """

    class_name = result["predicted_class"]

    if class_name not in CLASS_NAMES:

        raise ValueError(
            f"Unexpected prediction class: {class_name}"
        )

    destination = (
        CLASSIFIED_DIR / class_name
    )

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    # Generate a unique image identifier.
    image_id = uuid.uuid4().hex[:12]

    extension = Path(source_path).suffix.lower()

    output_path = destination / (
        f"{image_id}{extension}"
    )

    # Preserve the original uploaded image.
    import shutil

    shutil.copy2(
        source_path,
        output_path
    )

    # Prepare prediction history.
    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    write_header = (
        not HISTORY_FILE.exists()
        or HISTORY_FILE.stat().st_size == 0
    )

    fieldnames = [
        "image_id",
        "original_filename",
        "model",
        "predicted_class",
        "chinese_class",
        "confidence",
        "prediction_time_ms",
        "saved_path",
    ]

    with HISTORY_FILE.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        if write_header:
            writer.writeheader()

        writer.writerow({

            "image_id": image_id,

            "original_filename": original_filename,

            "model": result["model"],

            "predicted_class": class_name,

            "chinese_class": result["chinese_class"],

            "confidence": (
                ""
                if result.get("confidence") is None
                else float(result["confidence"])
            ),

            "prediction_time_ms": float(
                result["prediction_time_ms"]
            ),

            "saved_path": str(
                output_path.relative_to(ROOT)
            ),
        })

    return output_path


# =====================================================
# SECTION 06: MAIN APPLICATION ROUTE
# =====================================================

@main.route("/", methods=["GET", "POST"])
def index():
    """Display the application and process uploaded paintings."""

    result = None

    rejection = None

    image_preview = None

    error = None

    saved_path = None

    selected_model = "LOGISTIC_REGRESSION"

    if request.method == "POST":

        uploaded = (
            __import__("flask").request.files.get("painting")
        )

        selected_model = (
            __import__("flask").request.form.get(
                "model",
                "LOGISTIC_REGRESSION"
            )
        )

        # Validate the selected classifier.
        if selected_model not in MODEL_LABELS:

            error = "Please select a valid classifier."

        elif not uploaded or not uploaded.filename:

            error = "Please select a painting first."

        elif not allowed_file(uploaded.filename):

            error = "Only JPG, JPEG and PNG images are supported."

        else:

            request_start = time.perf_counter()

            try:

                original_filename = (
                    uploaded.filename
                    .replace("\\", "/")
                    .split("/")[-1]
                )

                extension = (
                    original_filename
                    .rsplit(".", 1)[1]
                    .lower()
                )

                # Use a temporary directory for processing.
                with tempfile.TemporaryDirectory() as temp_dir:

                    temp_path = (
                        Path(temp_dir)
                        / f"uploaded.{extension}"
                    )

                    uploaded.save(temp_path)

                    # -----------------------------------------
                    # STEP 1: ORIGINAL PREPROCESSING
                    # -----------------------------------------

                    processed = (
                        preprocessor.preprocess_image(
                            temp_path
                        )
                    )

                    # Generate preview before temporary cleanup.
                    image_preview = generate_image_preview(
                        temp_path,
                        extension
                    )

                    # -----------------------------------------
                    # STEP 2: OOD SCREENING
                    # -----------------------------------------

                    screening = ood_detector.evaluate(
                        grayscale=processed["grayscale"],
                        mask=processed["mask"]
                    )

                    print("\n========== INPUT SCREENING ==========")

                    print(
                        "Nearest painting distance:",
                        round(screening["distance"], 6)
                    )

                    print(
                        "Reference threshold:",
                        round(screening["threshold"], 6)
                    )

                    print(
                        "Screening result:",
                        "ACCEPTED"
                        if screening["accepted"]
                        else "REJECTED"
                    )

                    # -----------------------------------------
                    # STEP 3: REJECT UNSUPPORTED INPUT
                    # -----------------------------------------

                    if not screening["accepted"]:

                        rejection = {

                            "title": "Unsupported Image",

                            "message": (
                                "This image does not fall within "
                                "the structural feature distribution "
                                "of the Chinese paintings used for "
                                "training. It has not been assigned "
                                "to any aesthetic category. Please "
                                "upload a traditional Chinese painting."
                            ),

                            "distance": screening["distance"],

                            "threshold": screening["threshold"],

                        }

                        print(
                            "RESULT: IMAGE REJECTED BY OOD SCREENING."
                        )

                    # -----------------------------------------
                    # STEP 4: ORIGINAL CLASSIFICATION
                    # -----------------------------------------

                    else:

                        result = (
                            predictor.predict_preprocessed(

                                rgb=processed["rgb"],

                                hsv=processed["hsv"],

                                grayscale=processed["grayscale"],

                                mask=processed["mask"],

                                model_name=selected_model,
                            )
                        )

                        # Preserve original prediction fields.
                        result["model_label"] = (
                            MODEL_LABELS[selected_model]
                        )

                        # Prepare probability distribution.
                        probabilities = result.get(
                            "probabilities"
                        )

                        if probabilities is not None:

                            result["class_probabilities"] = [

                                {
                                    "name": name,

                                    "chinese": CLASS_NAMES[name],

                                    "value": float(probability) * 100,
                                }

                                for name, probability
                                in probabilities.items()

                            ]

                        else:

                            result["class_probabilities"] = None

                        # -------------------------------------
                        # STEP 5: SAVE ORIGINAL IMAGE + CSV
                        # -------------------------------------

                        saved_file = save_prediction(
                            result,
                            temp_path,
                            original_filename
                        )

                        saved_path = str(
                            saved_file.relative_to(ROOT)
                        )

                        # Total time includes preprocessing,
                        # screening, classification and saving.
                        result["total_time_ms"] = (
                            time.perf_counter()
                            - request_start
                        ) * 1000

                        result["screening_status"] = "PASSED"

                        result["screening_distance"] = (
                            screening["distance"]
                        )

                        print(
                            "\nRESULT: CLASSIFICATION COMPLETED."
                        )

            except Exception as exception:

                result = None

                rejection = None

                error = (
                    "Image processing failed: "
                    + str(exception)
                )

                print("\nAPPLICATION ERROR:", exception)

    # ---------------------------------------------
    # RENDER APPLICATION
    # ---------------------------------------------

    return render_template(

        "index.html",

        result=result,

        rejection=rejection,

        image_preview=image_preview,

        error=error,

        saved_path=saved_path,

        selected_model=selected_model,

        model_labels=MODEL_LABELS,
    )
