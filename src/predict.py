"""Prediction utilities for trained MNIST models."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image, ImageOps

try:
    from .config import IMAGE_SIZE, MODELS_DIR
    from .preprocessing import flatten_images, normalize_images
except ImportError:  # Allows Streamlit to import this file directly from src/
    from config import IMAGE_SIZE, MODELS_DIR
    from preprocessing import flatten_images, normalize_images


def load_artifact(path: str | Path) -> Any:
    """Load a saved model or pipeline artifact."""

    return joblib.load(path)


def preprocess_single_image(image: Image.Image) -> np.ndarray:
    """Prepare a user-supplied handwritten digit image for prediction.

    The image is converted to grayscale, resized to 28x28, normalized, and
    flattened to match the training input format. If the image background is
    light, it is inverted to match MNIST's dark background / bright digit style.
    """

    grayscale = ImageOps.grayscale(image)
    grayscale = ImageOps.fit(grayscale, (IMAGE_SIZE, IMAGE_SIZE))
    arr = np.array(grayscale)

    # MNIST digits are bright strokes on a dark background. Most uploaded images
    # are black ink on white paper, so invert light-background images.
    if arr.mean() > 127:
        arr = 255 - arr

    arr = arr.reshape(1, IMAGE_SIZE, IMAGE_SIZE)
    arr = flatten_images(normalize_images(arr))
    return arr


def predict_digit(model_path: str | Path, image: Image.Image) -> int:
    """Predict the digit class for one image using a saved artifact."""

    artifact = load_artifact(model_path)
    x = preprocess_single_image(image)
    prediction = artifact.predict(x)
    return int(prediction[0])


def available_models(models_dir: Path = MODELS_DIR) -> list[Path]:
    """Return available saved model artifacts."""

    if not models_dir.exists():
        return []
    return sorted(models_dir.glob("*.joblib"))
