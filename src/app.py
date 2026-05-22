"""Streamlit app for MNIST handwritten digit prediction.

Run directly from the project root with:

    streamlit run src/app.py

The ZIP already includes starter trained model artifacts. If the models folder is
empty, the app can rebuild lightweight starter models without TensorFlow or
matplotlib.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

try:
    from .config import METRICS_DIR, MODELS_DIR, OUTPUTS_DIR
    from .data_loader import limit_samples, load_mnist
    from .models import build_decision_tree
    from .predict import available_models, load_artifact, preprocess_single_image
    from .preprocessing import apply_pca, make_feature_dataframe, preprocess_mnist
except ImportError:  # Allows: streamlit run src/app.py
    from config import METRICS_DIR, MODELS_DIR, OUTPUTS_DIR
    from data_loader import limit_samples, load_mnist
    from models import build_decision_tree
    from predict import available_models, load_artifact, preprocess_single_image
    from preprocessing import apply_pca, make_feature_dataframe, preprocess_mnist


AUTO_TRAIN_SIZE = 10000
AUTO_TEST_SIZE = 2000


def get_model_files() -> list[Path]:
    """Return saved classifier artifacts, excluding standalone PCA transformers."""

    models = available_models(MODELS_DIR)
    return [model_path for model_path in models if not model_path.name.startswith("pca_")]


def _summary_metrics(y_true, y_pred) -> dict[str, float]:
    """Compute metrics without requiring matplotlib."""

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def create_starter_models() -> pd.DataFrame:
    """Train minimal starter models for the app without importing the full pipeline.

    This avoids optional plotting dependencies such as matplotlib. The full
    command-line pipeline is still available through `python -m src.train`.
    """

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_mnist()
    x_train_raw, y_train, x_test_raw, y_test = limit_samples(
        data.x_train, data.y_train, data.x_test, data.y_test, AUTO_TRAIN_SIZE, AUTO_TEST_SIZE
    )
    x_train, x_test = preprocess_mnist(x_train_raw, x_test_raw)

    # Keep a small pixel-feature export similar to the original notebook.
    make_feature_dataframe(x_train[: min(1000, len(x_train))]).to_csv(
        OUTPUTS_DIR / "sample_train_pixel_features.csv", index=False
    )

    results: dict[str, dict[str, float]] = {}

    baseline = build_decision_tree()
    baseline.fit(x_train, y_train)
    joblib.dump(baseline, MODELS_DIR / "decision_tree_no_pca.joblib")
    results["decision_tree_no_pca"] = _summary_metrics(y_test, baseline.predict(x_test))

    pca_10, _, _ = apply_pca(x_train, x_test, n_components=10)
    pca_10_model = Pipeline(steps=[("pca", pca_10), ("classifier", build_decision_tree())])
    pca_10_model.fit(x_train, y_train)
    joblib.dump(pca_10, MODELS_DIR / "pca_10.joblib")
    joblib.dump(pca_10_model, MODELS_DIR / "decision_tree_pca_10.joblib")
    results["decision_tree_pca_10"] = _summary_metrics(y_test, pca_10_model.predict(x_test))

    pca_2, _, _ = apply_pca(x_train, x_test, n_components=2)
    pca_2_model = Pipeline(steps=[("pca", pca_2), ("classifier", build_decision_tree())])
    pca_2_model.fit(x_train, y_train)
    joblib.dump(pca_2, MODELS_DIR / "pca_2.joblib")
    joblib.dump(pca_2_model, MODELS_DIR / "decision_tree_pca_2.joblib")
    results["decision_tree_pca_2"] = _summary_metrics(y_test, pca_2_model.predict(x_test))

    comparison_df = pd.DataFrame(results).transpose().sort_index()
    comparison_df.to_csv(METRICS_DIR / "metrics_comparison.csv")
    (METRICS_DIR / "starter_models_info.txt").write_text(
        f"Starter models were trained automatically from: {data.source}\n"
        f"Train samples: {len(x_train)}\n"
        f"Test samples: {len(x_test)}\n"
        "PNG plots are optional and are generated only by the full training pipeline when matplotlib is installed.\n",
        encoding="utf-8",
    )
    return comparison_df


def ensure_trained_models() -> list[Path]:
    """Create starter model artifacts automatically when they are missing."""

    model_files = get_model_files()
    if model_files:
        return model_files

    st.info(
        "No trained model artifacts were found, so the app will build starter "
        "models automatically. This happens only on the first run."
    )

    with st.spinner("Training starter digit models. Please wait..."):
        try:
            create_starter_models()
        except Exception as exc:
            st.error(
                "Automatic training failed. Install the requirements from requirements.txt, "
                "then run the app again."
            )
            st.exception(exc)
            st.stop()

    st.success("Starter models were created successfully. Reloading the app...")
    st.rerun()
    return get_model_files()


st.set_page_config(page_title="MNIST Digit Classifier", page_icon="🔢", layout="wide")

st.title("MNIST Handwritten Digit Classifier")
st.write(
    "Run the app directly with `streamlit run src/app.py`. "
    "Starter trained models are included in the ZIP, and missing models can be rebuilt automatically."
)

model_files = ensure_trained_models()

selected_model = st.sidebar.selectbox(
    "Select model", model_files, format_func=lambda p: p.stem.replace("_", " ").title()
)
model = load_artifact(selected_model)
st.sidebar.success(f"Loaded: {selected_model.name}")

mode = st.radio("Choose input mode", ["MNIST test sample", "Upload image"], horizontal=True)

if mode == "MNIST test sample":
    data = load_mnist()
    max_index = len(data.x_test) - 1
    sample_index = st.slider("Test sample index", min_value=0, max_value=max_index, value=0)

    image_array = data.x_test[sample_index]
    image = Image.fromarray(image_array)
    x = preprocess_single_image(image)
    prediction = int(model.predict(x)[0])

    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(image.resize((180, 180)), caption=f"True label: {int(data.y_test[sample_index])}")
    with col2:
        st.metric("Predicted digit", prediction)
        st.write("Use the slider to inspect different handwritten digit test samples.")
        if getattr(data, "source", "keras_mnist") == "sklearn_digits_fallback":
            st.caption(
                "TensorFlow/Keras MNIST was not available, so the app is using "
                "the built-in scikit-learn handwritten digits fallback dataset."
            )

else:
    uploaded_file = st.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        x = preprocess_single_image(image)
        prediction = int(model.predict(x)[0])
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(image, caption="Uploaded image", use_container_width=True)
        with col2:
            st.metric("Predicted digit", prediction)
            st.write("Uploaded images are converted to grayscale, resized to 28x28, normalized, and flattened.")

st.divider()
st.subheader("Saved Evaluation Outputs")
comparison_path = METRICS_DIR / "metrics_comparison.csv"
figure_path = OUTPUTS_DIR / "figures" / "metrics_comparison.png"

if comparison_path.exists():
    comparison_df = pd.read_csv(comparison_path, index_col=0)
    st.dataframe(comparison_df, use_container_width=True)
else:
    st.info("metrics_comparison.csv will appear here after running the pipeline.")

if figure_path.exists():
    st.image(str(figure_path), caption="Accuracy and F1 comparison")
else:
    st.caption("Metric plots are optional. Run `python -m src.train` after installing matplotlib to generate PNG figures.")
