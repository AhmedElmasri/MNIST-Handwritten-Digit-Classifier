# MNIST Handwritten Digit Classification Pipeline

## Project Overview

This project converts the original Jupyter Notebook `mnist_hand_writen_original.ipynb` into a clean, production-style machine learning pipeline.

The task is to classify handwritten digit images and compare model performance across three main setups:

1. Decision Tree without PCA
2. Decision Tree after PCA with 10 components
3. Decision Tree after PCA with 2 components

The original notebook also explored additional classifiers and PCA retaining 90% variance. These are preserved as optional experiments in the command-line training pipeline.

## Fixed Version: Streamlit Runs Directly

This ZIP includes starter trained model artifacts inside the `models/` folder, so the app can open directly without showing the previous missing-model warning.

Run from the project root:

```bash
streamlit run src/app.py
```

Windows shortcut:

```text
run_app.bat
```

macOS/Linux shortcut:

```bash
./run_app.sh
```

If the `models/` folder is deleted or empty, the app will rebuild lightweight starter models automatically. This automatic app training does **not** require TensorFlow or matplotlib.

## What Was Fixed

- Added starter model files into `models/`, so Streamlit can load immediately.
- Removed the app's dependency on matplotlib during first-run automatic training.
- Updated `src/app.py` so missing models are rebuilt using a lightweight internal starter-training function.
- Updated `src/evaluate.py` so the command-line pipeline can still train even if matplotlib is not installed; only PNG plots are skipped.
- Updated `src/models.py` so it works in both package mode and direct Streamlit mode.
- Updated `requirements.txt` to keep matplotlib and TensorFlow optional.

## Dataset Description

The original notebook uses the MNIST handwritten digit dataset loaded from Keras/TensorFlow.

- Training set: 60,000 images
- Test set: 10,000 images
- Image size: 28 x 28 pixels
- Classes: digits 0 to 9
- Preprocessing: pixel normalization from `[0, 255]` to `[0, 1]`, then flattening each image into 784 features

To make the project easier to run on normal student machines, `src/data_loader.py` works as follows:

1. It first tries to load the original Keras MNIST dataset.
2. If TensorFlow/Keras is not available, it automatically falls back to scikit-learn's built-in handwritten digits dataset and resizes it to 28 x 28.

The included starter models were trained from this fallback dataset so the app can run without TensorFlow.

## Project Structure

```text
mnist_handwritten_pipeline/
├── data/
│   ├── raw/
│   │   └── README.md
│   └── processed/
├── models/
│   ├── decision_tree_no_pca.joblib
│   ├── decision_tree_pca_10.joblib
│   ├── decision_tree_pca_2.joblib
│   ├── pca_10.joblib
│   └── pca_2.joblib
├── notebooks/
│   └── mnist_hand_writen_original.ipynb
├── outputs/
│   ├── figures/
│   ├── metrics/
│   │   ├── metrics_comparison.csv
│   │   └── starter_models_info.txt
│   └── sample_train_pixel_features.csv
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── models.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
├── run_app.bat
├── run_app.sh
├── README.md
└── requirements.txt
```

## Installation Steps

From the project root folder:

```bash
python -m venv .venv
```

Activate the environment.

Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The Streamlit app does not require TensorFlow or matplotlib in this fixed version.

## How to Run the Streamlit App

Run:

```bash
streamlit run src/app.py
```

Or on Windows:

```bash
python -m streamlit run src/app.py
```

The app allows you to:

- Select a saved trained model
- Test predictions on digit samples
- Upload a digit image for prediction
- View saved metric comparison outputs

## How to Run the Pipeline Manually

Run the core experiments:

```bash
python -m src.train
```

For a quick development test using fewer samples:

```bash
python -m src.train --train-size 10000 --test-size 2000
```

To reproduce the optional extra experiments from the notebook:

```bash
python -m src.train --include-extra
```

Optional extra experiments include:

- Gradient Boosting with PCA 2 components
- Logistic Regression with PCA 2 components
- SVM with PCA 2 components
- Gradient Boosting with PCA retaining 90% variance
- Decision Tree with PCA retaining 90% variance

## Optional Plot Dependencies

The pipeline saves CSV/JSON/text metrics without matplotlib. If matplotlib is not installed, PNG plots are skipped safely.

To enable PNG plots:

```bash
pip install matplotlib
python -m src.train
```

To force the original Keras MNIST loader:

```bash
pip install tensorflow
python -m src.train
```

## Expected Outputs

The fixed ZIP already includes:

```text
models/
├── decision_tree_no_pca.joblib
├── decision_tree_pca_10.joblib
├── decision_tree_pca_2.joblib
├── pca_10.joblib
└── pca_2.joblib

outputs/
├── sample_train_pixel_features.csv
└── metrics/
    ├── metrics_comparison.csv
    └── starter_models_info.txt
```

After running the full pipeline, additional reports and optional figures may be created in:

```text
outputs/metrics/
outputs/figures/
```

## Notes

- The original Decision Tree `max_depth=8` is preserved by default.
- PCA is fitted only on the training data, then applied to test data to avoid data leakage.
- The app uses saved `joblib` artifacts from the `models/` folder.
- The project can run in a lightweight environment without TensorFlow, matplotlib, or notebook execution.
