"""
config.py - one place for every path and setting.

The project supports several "models", one per dataset (see DATASETS below).
Each model gets its own folder in models/ and results/, and the app always shows
exactly which characters the selected model can recognise.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EMNIST_DIR = DATA_DIR / "emnist"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_FILENAME = "handwritten_character_model.keras"
CLASS_NAMES_FILENAME = "class_names.json"
METADATA_FILENAME = "metadata.json"

# ------------------------------------------------------------ image settings
IMAGE_SIZE = 28                 # every image is 28 x 28 pixels, like MNIST / EMNIST
CHARACTER_BOX = 20              # the character is scaled to fit a 20 x 20 box inside the 28 x 28 image
INPUT_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, 1)

MAX_UPLOAD_MB = 5
MIN_IMAGE_SIDE = 8              # smaller images are rejected
MAX_IMAGE_SIDE = 6000           # larger images are rejected (protects memory)
ALLOWED_EXTENSIONS = ["png", "jpg", "jpeg"]

# --------------------------------------------------------------- ML settings
RANDOM_STATE = 42
VALIDATION_FRACTION = 0.1       # share of the TRAINING set kept for validation
DEFAULT_EPOCHS = 15
BATCH_SIZE = 128
EARLY_STOPPING_PATIENCE = 4
TOP_K = 3

# ---------------------------------------------------------------- datasets
DIGITS = list("0123456789")
UPPERCASE = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
# EMNIST Balanced: 47 classes = digits + 26 letters + 11 lowercase letters that look different from their capitals.
# (The other 15 letters are merged: for example "C" means "c or C".)
BALANCED_CLASSES = DIGITS + UPPERCASE + list("abdefghnqrt")

DATASETS = {
    "mnist": {
        "title": "MNIST digits",
        "short": "Digits 0-9",
        "classes": DIGITS,
        "description": "MNIST: 70,000 handwritten digits (0-9). Digits only - this model cannot recognise letters.",
        "source": "http://yann.lecun.com/exdb/mnist/ (downloaded via Keras)",
    },
    "emnist_balanced": {
        "title": "EMNIST Balanced",
        "short": "Digits, letters A-Z and 11 lowercase letters (47 classes)",
        "classes": BALANCED_CLASSES,
        "emnist_split": "balanced",
        "description": ("EMNIST Balanced: 131,600 characters in 47 classes: digits 0-9, uppercase A-Z and 11 lowercase "
                        "letters (a, b, d, e, f, g, h, n, q, r, t). Other lowercase letters are merged with their "
                        "uppercase form, so a predicted 'C' can be 'c' or 'C'."),
        "source": "https://www.nist.gov/itl/products-and-services/emnist-dataset",
    },
    "emnist_letters": {
        "title": "EMNIST Letters",
        "short": "Letters A-Z, upper and lower case merged (26 classes)",
        "classes": UPPERCASE,
        "emnist_split": "letters",
        "description": ("EMNIST Letters: 145,600 handwritten letters in 26 classes. Upper and lowercase forms of a "
                        "letter share one class (shown as the capital letter). It contains no digits."),
        "source": "https://www.nist.gov/itl/products-and-services/emnist-dataset",
    },
}

EMNIST_ZIP_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"


def model_dir(dataset: str) -> Path:
    return MODELS_DIR / dataset


def results_dir(dataset: str) -> Path:
    return RESULTS_DIR / dataset
