# Face Recognition Pipeline

## Overview

A modular face recognition pipeline implementing classical computer vision techniques including Haar Cascade face detection, histogram equalization preprocessing, LBP and histogram feature extraction, multiple similarity metrics, and KNN classification.

## Requirements

- Python 3.8+
- OpenCV
- NumPy
- scikit-learn
- scikit-image
- matplotlib
- seaborn
- pandas
- python-docx
- kagglehub

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

The pipeline uses the **Labeled Faces in the Wild (LFW)** dataset from Kaggle.

**Automatic Download:**
The pipeline automatically downloads the dataset using `kagglehub` on first run.

**Manual Download:**
If automatic download fails, manually download from:
```
https://www.kaggle.com/datasets/jessicali9530/lfw-dataset
```
Extract to the `data/` directory.

## Usage

```bash
python main.py
```

## Project Structure

```
face_recognition_project/
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Dataset loading via kagglehub
│   ├── face_detector.py       # Haar Cascade face detection
│   ├── preprocessor.py        # Histogram equalization, normalization
│   ├── feature_extractor.py   # LBP and Histogram features
│   ├── similarity.py          # Euclidean and Cosine similarity
│   ├── classifier.py          # KNN classifier (k=3, k=5)
│   └── evaluator.py           # Metrics and visualizations
├── main.py                    # Entry point
├── requirements.txt
├── data/                      # Dataset location (auto-downloaded)
├── results/
│   ├── confusion_matrices/    # Confusion matrix plots
│   ├── detection_samples/      # Face detection visualizations
│   ├── figures/               # Comparison plots
│   └── metrics/              # JSON metrics
└── report/
    └── Face_Recognition_Report.docx  # report
```


## Output

### Metrics Generated
- Accuracy
- Precision
- Recall
- F1-Score
- R² Score
- MSE (Mean Squared Error)
- MAE (Mean Absolute Error)
- FAR (False Acceptance Rate)
- FRR (False Reject Rate)
- EER (Equal Error Rate)

### Visualizations
- Confusion matrices for each configuration
- Accuracy comparison bar charts
- FAR vs FRR ROC-like curves
- Similarity score distributions

## Technical Details

### Feature Extraction Methods

**Local Binary Pattern (LBP):**
- Captures texture information
- Histogram-based representation
- Rotation invariant (with uniform patterns)

**Histogram Features:**
- Global intensity distribution
- 256 bins for grayscale values
- L1 normalized

### Classification

**K-Nearest Neighbors (KNN):**
- Non-parametric method
- Distance-weighted voting
- Tested with k=3 and k=5

### Similarity Metrics

**Euclidean Distance:**
```
d = sqrt(sum((f1 - f2)^2))
```

**Cosine Similarity:**
```
s = (f1 · f2) / (||f1|| × ||f2||)
```

## Report Included

A full report included at `report/Face_Recognition_Report.docx` with:
- Dataset description
- Methodology explanation
- Experimental results
- Confusion matrices and plots
- Discussion of LBP vs Histogram robustness
- Failure case analysis
