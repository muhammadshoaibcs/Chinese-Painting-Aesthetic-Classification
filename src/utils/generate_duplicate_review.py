
"""
Chinese Painting Aesthetic Classification

Phase 02: Manual Duplicate Review Report

Purpose:
    Generate a local HTML report containing side-by-side
    comparisons of perceptual duplicate candidates.

Output:
    outputs/reports/duplicate_review.html
"""

# Import standard Python libraries.
from pathlib import Path
from html import escape
import json
import unicodedata

# Import data management library.
import pandas as pd


# =====================================================
# SECTION 01: PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES_PATH = (
    METRICS_DIR / "near_duplicate_candidates.csv"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "CUC-2019"
    / "Paints Information.csv"
)

REPORT_PATH = REPORTS_DIR / "duplicate_review.html"


# =====================================================
# SECTION 02: METADATA UTILITIES
# =====================================================

def normalize_filename(value):
    """Normalize Unicode filenames for matching."""

    return unicodedata.normalize(
        "NFC", str(value).strip()
    )


def load_metadata():
    """Load original Chinese painting metadata."""

    metadata = pd.read_csv(
        METADATA_PATH,
        encoding="gb18030",
        dtype=str
    ).fillna("Not available")

    metadata["match_key"] = metadata[
        "文件名"
    ].apply(normalize_filename)

    return metadata.set_index(
        "match_key"
    ).to_dict(orient="index")


# =====================================================
# SECTION 03: IMAGE PANEL GENERATION
# =====================================================

def generate_image_panel(
    filename,
    relative_path,
    class_name,
    metadata
):
    """Generate an image panel with original metadata."""

    # Convert the local image path into a file URI.
    image_path = (
        PROJECT_ROOT / relative_path
    ).resolve()

    image_uri = escape(
        image_path.as_uri(),
        quote=True
    )

    # Retrieve the original painting metadata.
    record = metadata.get(
        normalize_filename(filename),
        {}
    )

    title = escape(
        str(record.get("作品名称", "Not available"))
    )

    artist = escape(
        str(record.get("作者", "Not available"))
    )

    dominance = escape(
        str(record.get("优势度评分", "N/A"))
    )

    pleasure = escape(
        str(record.get("愉悦度评分", "N/A"))
    )

    arousal = escape(
        str(record.get("唤醒度评分", "N/A"))
    )

    return f"""
    <div class="image-panel">

        <a href="{image_uri}" target="_blank">
            <img src="{image_uri}"
                 alt="{escape(filename)}">
        </a>

        <h3>{escape(filename)}</h3>

        <p><b>Class:</b> {escape(class_name)}</p>
        <p><b>Painting:</b> {title}</p>
        <p><b>Artist:</b> {artist}</p>

        <p><b>Dominance:</b> {dominance}</p>
        <p><b>Pleasure:</b> {pleasure}</p>
        <p><b>Arousal:</b> {arousal}</p>

    </div>
    """


# =====================================================
# SECTION 04: CANDIDATE CARD GENERATION
# =====================================================

def generate_candidate_card(row, pair_id, metadata):
    """Generate one complete candidate comparison."""

    first_panel = generate_image_panel(
        row.image_1,
        row.path_1,
        row.class_1,
        metadata
    )

    second_panel = generate_image_panel(
        row.image_2,
        row.path_2,
        row.class_2,
        metadata
    )

    class_status = (
        "Same class"
        if row.class_1 == row.class_2
        else "Cross-class candidate"
    )

    return f"""
    <section class="candidate">

        <h2>Candidate {pair_id}</h2>

        <div class="metrics">

            <span>
                Type: {escape(row.similarity_type)}
            </span>

            <span>
                pHash: {row.phash_distance}/64
            </span>

            <span>
                dHash: {row.dhash_distance}/64
            </span>

            <span>{class_status}</span>

        </div>

        <div class="comparison">

            {first_panel}

            {second_panel}

        </div>

        <div class="review">

            <label>Review decision:</label>

            <select id="{pair_id}_decision">

                <option value="pending">
                    Pending review
                </option>

                <option value="same_painting">
                    Same painting
                </option>

                <option value="related_artwork">
                    Related but distinct artwork
                </option>

                <option value="different_painting">
                    Different painting
                </option>

                <option value="uncertain">
                    Uncertain
                </option>

            </select>

            <label>Review notes:</label>

            <textarea id="{pair_id}_notes"
                placeholder="Record visual observations..."
            ></textarea>

        </div>

    </section>
    """


# =====================================================
# SECTION 05: MAIN REPORT GENERATION
# =====================================================

def main():
    """Generate the complete HTML review report."""

    candidates = pd.read_csv(
        CANDIDATES_PATH,
        encoding="utf-8-sig"
    )

    metadata = load_metadata()

    cards = []

    review_records = []

    # Generate one comparison card for each candidate.
    for index, row in enumerate(
        candidates.itertuples(index=False),
        start=1
    ):

        pair_id = f"P{index:02d}"

        cards.append(
            generate_candidate_card(
                row,
                pair_id,
                metadata
            )
        )

        review_records.append({
            "pair_id": pair_id,
            "image_1": row.image_1,
            "image_2": row.image_2,
            "path_1": row.path_1,
            "path_2": row.path_2,
            "class_1": row.class_1,
            "class_2": row.class_2,
            "phash_distance": int(row.phash_distance),
            "dhash_distance": int(row.dhash_distance),
            "similarity_type": row.similarity_type,
        })

    # Prepare records for JavaScript export.
    records_json = json.dumps(
        review_records,
        ensure_ascii=True
    ).replace("<", "\\u003c")

    # Construct the HTML document.
    html = """
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1">

<title>CUC-2019 Duplicate Review</title>

<style>

body {
    font-family: Arial, sans-serif;
    background: #f4f6f8;
    color: #263238;
    margin: 30px;
}

header, .candidate {
    max-width: 1200px;
    margin: 0 auto 25px;
    background: white;
    padding: 25px;
    border-radius: 10px;
    border: 1px solid #dce2e8;
}

h1, h2 {
    color: #244563;
}

.comparison {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
}

.image-panel {
    border: 1px solid #ddd;
    padding: 15px;
    border-radius: 8px;
    min-width: 0;
}

.image-panel img {
    width: 100%;
    height: 420px;
    object-fit: contain;
    background: #eee;
}

.metrics {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 20px;
}

.metrics span {
    background: #e8eff6;
    padding: 8px 12px;
    border-radius: 5px;
}

.review {
    margin-top: 20px;
    background: #f5f7fa;
    padding: 20px;
    border-radius: 8px;
}

label {
    display: block;
    margin: 10px 0;
    font-weight: bold;
}

select, textarea {
    box-sizing: border-box;
    width: 100%;
    padding: 10px;
    font-size: 15px;
}

textarea {
    min-height: 90px;
}

button {
    background: #244563;
    color: white;
    padding: 12px 20px;
    border: none;
    border-radius: 5px;
    cursor: pointer;
}

@media (max-width: 700px) {
    .comparison {
        grid-template-columns: 1fr;
    }
}

</style>

</head>

<body>

<header>

<h1>CUC-2019 Painting Duplicate Review</h1>

<p>
Chinese Painting Aesthetic Classification
</p>

<p>
Compare the original images, painting composition,
artwork titles, artists and aesthetic categories.
</p>

<p>
Do not classify two paintings as duplicates solely
because their perceptual hash distances are low.
</p>

<button onclick="exportReview()">
    Export Review Decisions
</button>

</header>

"""

    # Insert all candidate comparison cards.
    html += "\n".join(cards)

    # Add JavaScript for exporting review decisions.
    html += """
<script>

const records = """ + records_json + """;

function exportReview() {

    const results = records.map(record => ({

        ...record,

        review_status: document.getElementById(
            record.pair_id + "_decision"
        ).value,

        review_notes: document.getElementById(
            record.pair_id + "_notes"
        ).value

    }));

    const pending = results.filter(
        record => record.review_status === "pending"
    );

    if (pending.length > 0) {

        alert(
            "Please review all candidates before exporting."
        );

        return;
    }

    const blob = new Blob(
        [JSON.stringify(results, null, 4)],
        {type: "application/json"}
    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;

    link.download = "duplicate_review_decisions.json";

    document.body.appendChild(link);

    link.click();

    link.remove();

    setTimeout(
        () => URL.revokeObjectURL(url),
        1000
    );
}

</script>

</body>
</html>
"""

    # Save the generated report.
    REPORT_PATH.write_text(
        html,
        encoding="utf-8"
    )

    print("=" * 60)
    print("DUPLICATE REVIEW REPORT GENERATED")
    print("=" * 60)

    print("Total candidate pairs:", len(candidates))
    print("Report location:", REPORT_PATH)

    print("\nOpen the HTML report in your browser.")


if __name__ == "__main__":
    main()
