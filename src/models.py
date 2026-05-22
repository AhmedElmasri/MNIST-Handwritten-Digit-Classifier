"""Model definitions used by the MNIST experiments."""
from __future__ import annotations

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from .config import DEFAULT_TREE_MAX_DEPTH, RANDOM_STATE
except ImportError:  # Allows Streamlit/direct imports from src/
    from config import DEFAULT_TREE_MAX_DEPTH, RANDOM_STATE


def build_decision_tree(max_depth: int = DEFAULT_TREE_MAX_DEPTH) -> DecisionTreeClassifier:
    """Create the Decision Tree classifier used in the original notebook."""

    return DecisionTreeClassifier(max_depth=max_depth, random_state=RANDOM_STATE)


def build_extra_classifiers() -> dict:
    """Additional classifiers explored in the notebook for PCA-based features."""

    return {
        "gradient_boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "svm_rbf": SVC(kernel="rbf", random_state=RANDOM_STATE),
    }
