"""Data loading utilities for the MNIST handwritten digit dataset.

The original notebook loads MNIST from Keras. This module keeps that behavior
when TensorFlow/Keras is installed. To make the Streamlit app runnable directly
in lightweight environments, it also includes a safe fallback to scikit-learn's
built-in handwritten digits dataset, resized to 28x28 so the rest of the
pipeline still receives image arrays with the same shape as MNIST.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

try:
    from .config import RANDOM_STATE
except ImportError:  # Allows direct imports from src/
    from config import RANDOM_STATE


@dataclass(frozen=True)
class MNISTData:
    """Container for raw handwritten digit train/test arrays."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    source: str = "keras_mnist"


def _load_keras_mnist() -> MNISTData:
    """Load the original Keras MNIST dataset used by the notebook."""

    try:
        from keras.datasets import mnist
    except ImportError:
        from tensorflow.keras.datasets import mnist

    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    return MNISTData(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        source="keras_mnist",
    )


def _resize_sklearn_digits_to_mnist_shape(images: np.ndarray) -> np.ndarray:
    """Resize sklearn 8x8 digit images to 28x28 MNIST-style arrays."""

    from PIL import Image

    resized_images = []
    resampling = getattr(Image, "Resampling", Image).LANCZOS

    for image in images:
        # sklearn digits are in the range [0, 16]. Convert them to [0, 255]
        # so downstream normalization is identical to the MNIST path.
        image_uint8 = np.clip((image / 16.0) * 255.0, 0, 255).astype("uint8")
        pil_image = Image.fromarray(image_uint8, mode="L")
        pil_image = pil_image.resize((28, 28), resample=resampling)
        resized_images.append(np.array(pil_image, dtype="uint8"))

    return np.stack(resized_images, axis=0)


def _load_sklearn_digits_fallback() -> MNISTData:
    """Load a no-download fallback dataset for direct Streamlit execution.

    This fallback is used only when TensorFlow/Keras MNIST cannot be imported or
    loaded. It keeps the project runnable without requiring a large TensorFlow
    installation, while preserving the same preprocessing, PCA, model training,
    evaluation, and prediction pipeline structure.
    """

    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    x = _resize_sklearn_digits_to_mnist_shape(digits.images)
    y = digits.target.astype("int64")

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return MNISTData(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        source="sklearn_digits_fallback",
    )


def load_mnist() -> MNISTData:
    """Load handwritten digit data.

    Priority:
    1. Keras MNIST, matching the original notebook.
    2. scikit-learn handwritten digits fallback, resized to 28x28, when
       TensorFlow/Keras is unavailable or MNIST cannot be downloaded.
    """

    try:
        return _load_keras_mnist()
    except Exception:
        return _load_sklearn_digits_fallback()


def limit_samples(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    train_size: int | None = None,
    test_size: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Optionally reduce dataset size for faster development runs.

    This does not change the model logic. It only shortens runtime when a small
    proof run is needed.
    """

    if train_size is not None:
        x_train = x_train[:train_size]
        y_train = y_train[:train_size]
    if test_size is not None:
        x_test = x_test[:test_size]
        y_test = y_test[:test_size]
    return x_train, y_train, x_test, y_test
