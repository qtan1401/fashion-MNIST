"""Central configuration for the Fashion-MNIST ML & DA project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

CACHE_FILE = DATA_DIR / "fashion_mnist.npz"
RESULTS_FILE = REPORTS_DIR / "results_summary.json"

SEED = 42
VAL_SIZE = 10_000
SMALL_TRAIN_SIZE = 3_000
NUM_CLASSES = 10
IMAGE_SHAPE = (28, 28, 1)
FLAT_DIM = 784

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

# Semantic macro-groups useful for Data Analysis & Error Analysis
CLASS_GROUPS = {
    "Tops": [0, 2, 4, 6],       # T-shirt/top, Pullover, Coat, Shirt
    "Footwear": [5, 7, 9],      # Sandal, Sneaker, Ankle boot
    "Other": [1, 3, 8],         # Trouser, Dress, Bag
}


def ensure_directories() -> None:
    """Create output directories if they do not exist."""
    for directory in (DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
