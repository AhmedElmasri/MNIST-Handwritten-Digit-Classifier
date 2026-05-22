"""Preprocessing and PCA transformation utilities."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

try:
    from .config import IMAGE_SIZE, RANDOM_STATE
except ImportError:  # Allows direct script imports from src/
    from config import IMAGE_SIZE, RANDOM_STATE


def normalize_images(x: np.ndarray) -> np.ndarray:
    """Scale pixel values from [0, 255] to [0, 1]."""

    return x.astype("float32") / 255.0


def flatten_images(x: np.ndarray) -> np.ndarray:
    """Convert 28x28 images to 784 flat features."""

    return x.reshape(-1, IMAGE_SIZE * IMAGE_SIZE)


def preprocess_mnist(
    x_train: np.ndarray, x_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize and flatten train/test image arrays."""

    x_train_processed = flatten_images(normalize_images(x_train))
    x_test_processed = flatten_images(normalize_images(x_test))
    return x_train_processed, x_test_processed


def make_feature_dataframe(x: np.ndarray) -> pd.DataFrame:
    """Create the pixel1 ... pixel784 DataFrame used in the notebook."""

    feature_cols = [f"pixel{i + 1}" for i in range(x.shape[1])]
    return pd.DataFrame(x, columns=feature_cols)


def apply_pca(
    x_train: np.ndarray,
    x_test: np.ndarray,
    n_components: int | float,
) -> Tuple[PCA, np.ndarray, np.ndarray]:
    """Fit PCA on training data and transform both train and test sets.

    n_components may be an integer (for example 10 or 2) or a variance ratio
    such as 0.90.
    """

    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    x_train_pca = pca.fit_transform(x_train)
    x_test_pca = pca.transform(x_test)
    return pca, x_train_pca, x_test_pca
