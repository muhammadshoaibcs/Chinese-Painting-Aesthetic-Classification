
"""
Inspect original structural features and PCA
for leakage-free nested cross-validation.
"""

from pathlib import Path
import pandas as pd

from scripts.extract_f06_test_features import load_verified_pca


ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = (
    ROOT
    / "outputs/features/structural/"
    / "train_structural_features.csv"
)

REDUCED_PATH = (
    ROOT
    / "outputs/features/structural_reduced/"
    / "train_structural_reduced_features.csv"
)


def inspect_file(path):

    print("\n" + "=" * 65)
    print("FILE:", path.name)
    print("=" * 65)

    if not path.exists():
        print("FILE NOT FOUND")
        return None

    df = pd.read_csv(
        path,
        dtype={"sample_id": str}
    )

    print("Shape:", df.shape)
    print("Unique samples:", df["sample_id"].nunique())

    print("\nFirst columns:")
    print(df.columns[:15].tolist())

    print("\nLast columns:")
    print(df.columns[-15:].tolist())

    return df


def main():

    raw = inspect_file(RAW_PATH)

    reduced = inspect_file(REDUCED_PATH)

    print("\n========== PCA MODEL INSPECTION ==========")

    pca, hog_columns = load_verified_pca()

    print("PCA components:", pca.n_components_)
    print("PCA input dimensions:", pca.n_features_in_)
    print("HOG columns:", len(hog_columns))

    print(
        "Explained variance:",
        pca.explained_variance_ratio_.sum()
    )

    if raw is not None:

        missing = [
            col for col in hog_columns
            if col not in raw.columns
        ]

        print("\n========== RAW FEATURE COMPATIBILITY ==========")

        print("Missing HOG columns:", len(missing))

        if missing:
            print("Examples:", missing[:10])

        else:
            print("All PCA input columns are available.")

            hog = raw[hog_columns].to_numpy(
                dtype=float
            )

            print("Raw HOG shape:", hog.shape)

            transformed = pca.transform(hog)

            print(
                "Transformed PCA shape:",
                transformed.shape
            )

    if raw is not None and reduced is not None:

        print("\n========== SAMPLE ALIGNMENT ==========")

        print(
            "Same sample IDs:",
            set(raw["sample_id"]) == set(reduced["sample_id"])
        )

    print("\n========== INSPECTION COMPLETED ==========")


if __name__ == "__main__":
    main()
