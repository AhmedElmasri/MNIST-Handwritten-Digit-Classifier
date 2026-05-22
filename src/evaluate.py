"""Evaluation, reporting, and plotting helpers.

Matplotlib is optional. When it is not installed, the pipeline still trains and
saves metrics; only PNG figures are skipped. This keeps the Streamlit app usable
in lightweight environments.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

try:
    from .config import CLASS_LABELS, FIGURES_DIR, METRICS_DIR
except ImportError:  # Allows direct imports from src/
    from config import CLASS_LABELS, FIGURES_DIR, METRICS_DIR


def _get_pyplot():
    """Return matplotlib.pyplot when available; otherwise return None."""

    try:
        import matplotlib.pyplot as plt

        return plt
    except ModuleNotFoundError:
        return None


def _write_plot_skip_note(figures_dir: Path, filename: str) -> Path:
    """Create a small note explaining that a figure was skipped."""

    figures_dir.mkdir(parents=True, exist_ok=True)
    note_path = figures_dir / filename
    note_path.write_text(
        "Figure generation was skipped because matplotlib is not installed.\n"
        "Install matplotlib and rerun the pipeline if you need PNG plots.\n",
        encoding="utf-8",
    )
    return note_path


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute the main classification metrics."""

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def save_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    experiment_name: str,
    metrics_dir: Path = METRICS_DIR,
) -> Dict[str, float]:
    """Save text, JSON, and CSV reports for one experiment."""

    metrics_dir.mkdir(parents=True, exist_ok=True)
    report_text = classification_report(y_true, y_pred, zero_division=0)
    report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    summary = compute_metrics(y_true, y_pred)

    (metrics_dir / f"{experiment_name}_classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )
    pd.DataFrame(report_dict).transpose().to_csv(
        metrics_dir / f"{experiment_name}_classification_report.csv"
    )
    (metrics_dir / f"{experiment_name}_summary.json").write_text(
        json.dumps(summary, indent=4), encoding="utf-8"
    )
    return summary


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    experiment_name: str,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Save a confusion matrix image for one experiment when matplotlib exists."""

    plt = _get_pyplot()
    if plt is None:
        return _write_plot_skip_note(figures_dir, f"{experiment_name}_confusion_matrix_skipped.txt")

    figures_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm)
    ax.set_title(f"Confusion Matrix - {experiment_name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(CLASS_LABELS)
    ax.set_yticks(CLASS_LABELS)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    output_path = figures_dir / f"{experiment_name}_confusion_matrix.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_metrics_comparison(
    results: Dict[str, Dict[str, float]],
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> pd.DataFrame:
    """Save a comparison table and optionally a bar chart for all experiments."""

    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    comparison_df = pd.DataFrame(results).transpose().sort_index()
    comparison_df.to_csv(metrics_dir / "metrics_comparison.csv")

    plt = _get_pyplot()
    if plt is None:
        _write_plot_skip_note(figures_dir, "metrics_comparison_skipped.txt")
        return comparison_df

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comparison_df.index))
    width = 0.35
    ax.bar(x - width / 2, comparison_df["accuracy"], width, label="accuracy")
    ax.bar(x + width / 2, comparison_df["f1_macro"], width, label="f1_macro")
    ax.set_title("MNIST Experiment Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("Experiment")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df.index, rotation=45, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "metrics_comparison.png", dpi=150)
    plt.close(fig)

    return comparison_df


def save_pca_scatter(
    x_train_pca_2: np.ndarray,
    y_train: np.ndarray,
    output_path: Path = FIGURES_DIR / "pca_2_components_scatter.png",
    max_points: int = 5000,
) -> Path:
    """Save a 2D PCA scatter plot when matplotlib exists."""

    plt = _get_pyplot()
    if plt is None:
        return _write_plot_skip_note(output_path.parent, "pca_2_components_scatter_skipped.txt")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_points = min(max_points, x_train_pca_2.shape[0])

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        x_train_pca_2[:n_points, 0],
        x_train_pca_2[:n_points, 1],
        c=y_train[:n_points],
        s=8,
        alpha=0.7,
    )
    ax.set_title("PCA 2D Projection of Handwritten Digits")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    fig.colorbar(scatter, ax=ax, label="Digit label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
