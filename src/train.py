"""Command-line training pipeline for the MNIST classification project."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from .config import (
    DEFAULT_PCA_VARIANCE,
    DEFAULT_TREE_MAX_DEPTH,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
)
from .data_loader import limit_samples, load_mnist
from .evaluate import (
    save_classification_report,
    save_confusion_matrix_plot,
    save_metrics_comparison,
    save_pca_scatter,
)
from .models import build_decision_tree, build_extra_classifiers
from .preprocessing import apply_pca, make_feature_dataframe, preprocess_mnist


def train_and_evaluate_model(
    experiment_name: str,
    model,
    x_train,
    y_train,
    x_test,
    y_test,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, float]:
    """Fit a model, save it, evaluate it, and return summary metrics."""

    models_dir.mkdir(parents=True, exist_ok=True)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    model_path = models_dir / f"{experiment_name}.joblib"
    joblib.dump(model, model_path)

    summary = save_classification_report(y_test, y_pred, experiment_name)
    save_confusion_matrix_plot(y_test, y_pred, experiment_name)
    return summary


def run_pipeline(
    include_extra: bool = False,
    train_size: int | None = None,
    test_size: int | None = None,
    max_depth: int = DEFAULT_TREE_MAX_DEPTH,
) -> pd.DataFrame:
    """Run the MNIST experiments from the original notebook.

    Core experiments:
    1. Decision Tree without PCA
    2. Decision Tree with PCA 10 components
    3. Decision Tree with PCA 2 components

    Optional extra experiments reproduce the additional notebook checks:
    - Gradient Boosting, Logistic Regression, and SVM on PCA-2 features
    - PCA retaining 90% variance followed by Gradient Boosting and Decision Tree
    """

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    data = load_mnist()
    x_train_raw, y_train, x_test_raw, y_test = limit_samples(
        data.x_train, data.y_train, data.x_test, data.y_test, train_size, test_size
    )
    x_train, x_test = preprocess_mnist(x_train_raw, x_test_raw)

    # Keep a pixel DataFrame export because the notebook explicitly created one.
    make_feature_dataframe(x_train[:1000]).to_csv(
        OUTPUTS_DIR / "sample_train_pixel_features.csv", index=False
    )

    results: Dict[str, Dict[str, float]] = {}

    # Baseline: Decision Tree without PCA.
    baseline = build_decision_tree(max_depth=max_depth)
    results["decision_tree_no_pca"] = train_and_evaluate_model(
        "decision_tree_no_pca", baseline, x_train, y_train, x_test, y_test
    )

    # PCA 10 components + Decision Tree.
    pca_10, x_train_pca_10, x_test_pca_10 = apply_pca(x_train, x_test, n_components=10)
    joblib.dump(pca_10, MODELS_DIR / "pca_10.joblib")
    pca_10_model = Pipeline(
        steps=[("pca", pca_10), ("classifier", build_decision_tree(max_depth=max_depth))]
    )
    results["decision_tree_pca_10"] = train_and_evaluate_model(
        "decision_tree_pca_10", pca_10_model, x_train, y_train, x_test, y_test
    )

    # PCA 2 components + Decision Tree.
    pca_2, x_train_pca_2, x_test_pca_2 = apply_pca(x_train, x_test, n_components=2)
    joblib.dump(pca_2, MODELS_DIR / "pca_2.joblib")
    save_pca_scatter(x_train_pca_2, y_train)
    pca_2_model = Pipeline(
        steps=[("pca", pca_2), ("classifier", build_decision_tree(max_depth=max_depth))]
    )
    results["decision_tree_pca_2"] = train_and_evaluate_model(
        "decision_tree_pca_2", pca_2_model, x_train, y_train, x_test, y_test
    )

    if include_extra:
        for clf_name, clf in build_extra_classifiers().items():
            pipeline = Pipeline(steps=[("pca", pca_2), ("classifier", clf)])
            results[f"{clf_name}_pca_2"] = train_and_evaluate_model(
                f"{clf_name}_pca_2", pipeline, x_train, y_train, x_test, y_test
            )

        pca_var, x_train_pca_var, x_test_pca_var = apply_pca(
            x_train, x_test, n_components=DEFAULT_PCA_VARIANCE
        )
        joblib.dump(pca_var, MODELS_DIR / "pca_90_variance.joblib")
        (METRICS_DIR / "pca_90_variance_components.json").write_text(
            json.dumps({"n_components": int(pca_var.n_components_)}, indent=4),
            encoding="utf-8",
        )

        gb_pipeline = Pipeline(
            steps=[("pca", pca_var), ("classifier", build_extra_classifiers()["gradient_boosting"])]
        )
        results["gradient_boosting_pca_90_variance"] = train_and_evaluate_model(
            "gradient_boosting_pca_90_variance", gb_pipeline, x_train, y_train, x_test, y_test
        )

        dt_pipeline = Pipeline(
            steps=[("pca", pca_var), ("classifier", build_decision_tree(max_depth=max_depth))]
        )
        results["decision_tree_pca_90_variance"] = train_and_evaluate_model(
            "decision_tree_pca_90_variance", dt_pipeline, x_train, y_train, x_test, y_test
        )

    return save_metrics_comparison(results)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MNIST ML pipeline.")
    parser.add_argument(
        "--include-extra",
        action="store_true",
        help="Run optional extra classifiers from the notebook. This can take longer.",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=None,
        help="Optional number of training samples for quick development runs.",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=None,
        help="Optional number of test samples for quick development runs.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_TREE_MAX_DEPTH,
        help="Decision Tree max depth. Default matches the notebook.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    comparison = run_pipeline(
        include_extra=args.include_extra,
        train_size=args.train_size,
        test_size=args.test_size,
        max_depth=args.max_depth,
    )
    print("\nPipeline completed. Metrics comparison:")
    print(comparison.round(4))
    print("\nSaved models in:", MODELS_DIR)
    print("Saved outputs in:", OUTPUTS_DIR)


if __name__ == "__main__":
    main()
