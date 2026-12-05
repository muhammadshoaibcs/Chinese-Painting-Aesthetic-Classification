# Chinese-Painting-Aesthetic-Classification
Research project for five-category Chinese painting aesthetic classification using DIP and machine learning

# Chinese Painting Aesthetic Classification

## Project Overview

This project investigates the automated aesthetic classification of traditional Chinese paintings using digital image processing, handcrafted visual feature extraction, and machine learning techniques.

The research focuses on identifying visual characteristics such as color distribution, texture, composition, and structural patterns associated with different aesthetic categories.

## Research Objectives

- Develop a reproducible Chinese painting classification pipeline.
- Extract meaningful color, texture, and structural features.
- Compare individual feature extraction methods.
- Investigate feature fusion to improve classification performance.
- Evaluate multiple machine learning classifiers.
- Assess classification robustness under image degradation.
- Develop an interactive image classification application.

## Proposed Methodology

1. Dataset acquisition and preparation.
2. Image preprocessing.
3. Handcrafted feature extraction.
4. Feature normalization and fusion.
5. Machine learning model training.
6. Performance evaluation and comparison.
7. Robustness analysis.
8. Interactive classification application.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Cross-validation performance
- Computational efficiency

## Development Environment

| Component | Specification |
|---|---|
| Operating System | macOS Catalina 10.15 |
| Python | 3.11.13 |
| Environment | Conda — DIP-Painting |
| Computation | CPU-based |
| Image Processing | OpenCV, scikit-image, Pillow |
| Machine Learning | scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Version Control | Git and GitHub |

## Installation

Create and activate the Conda environment:

```bash
conda create -n DIP-Painting python=3.11.13
conda activate DIP-Painting
```

Install project dependencies:

```bash
python -m pip install -r requirements.txt
```

For reproducing the recorded Python dependency versions:

```bash
python -m pip install -r requirements-lock.txt
```

## Project Structure

```text
Chinese-Painting-Aesthetic-Classification/
├── app/
├── configs/
├── datasets/
├── models/
├── outputs/
├── src/
│   ├── evaluation/
│   ├── features/
│   ├── models/
│   ├── preprocessing/
│   └── utils/
├── tests/
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

## Reproducibility

The project uses version-pinned dependencies, centralized YAML configuration, fixed random seeds, and documented experimental procedures to support reproducible research.

## Academic Context

- Course: Digital Image Processing
- Program: Computer Science and Technology
- University: Nanjing Forestry University

## Project Status

Under active development. Experimental results, dataset documentation, trained models, and evaluation procedures will be documented as implementation progresses.