"""Project configuration and shared paths."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"

RANDOM_STATE = 42
IMAGE_SIZE = 28
N_FEATURES = IMAGE_SIZE * IMAGE_SIZE
CLASS_LABELS = list(range(10))

DEFAULT_TREE_MAX_DEPTH = 8
DEFAULT_PCA_COMPONENTS = [10, 2]
DEFAULT_PCA_VARIANCE = 0.90
