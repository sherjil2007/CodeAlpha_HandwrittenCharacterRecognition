"""
predict.py - load a saved CNN and predict the character in ONE image.

The same function serves uploaded files, drawings and the training script's own
consistency check, and it always uses image_preprocessing.py.

Command line:
    python predict.py my_digit.png                       # MNIST digit model
    python predict.py my_letter.png --dataset emnist_balanced
"""

import argparse
import json
from typing import Dict, List, Optional

import numpy as np

from image_preprocessing import ImageValidationError, PreprocessResult, preprocess_canvas, preprocess_image
from src.config import (
    CHARACTER_BOX,
    CLASS_NAMES_FILENAME,
    DATASETS,
    METADATA_FILENAME,
    MODEL_FILENAME,
    TOP_K,
    model_dir,
)

_MODEL_CACHE: Dict[str, object] = {}


class ModelNotFoundError(FileNotFoundError):
    """Raised when a trained model does not exist yet."""


def available_models() -> List[str]:
    """Dataset keys that have a trained model on disk."""
    return [name for name in DATASETS if (model_dir(name) / MODEL_FILENAME).exists()]


def load_class_names(dataset: str) -> List[str]:
    """Characters the model can recognise, in output order."""
    path = model_dir(dataset) / CLASS_NAMES_FILENAME
    if not path.exists():
        return list(DATASETS[dataset]["classes"])
    return json.loads(path.read_text(encoding="utf-8"))


def load_metadata(dataset: str) -> Optional[Dict]:
    """models/<dataset>/metadata.json (None if missing)."""
    path = model_dir(dataset) / METADATA_FILENAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def get_character_box(dataset: str) -> int:
    """Character size measured on the training data (saved by train_model.py); default 20."""
    metadata = load_metadata(dataset) or {}
    return int(metadata.get("character_box", CHARACTER_BOX))


def preprocess_upload(source, dataset: str = "mnist") -> PreprocessResult:
    """Preprocess an uploaded image exactly like the training images of this dataset."""
    return preprocess_image(source, character_box=get_character_box(dataset))


def preprocess_drawing(rgba_array, dataset: str = "mnist") -> PreprocessResult:
    """Preprocess a canvas drawing exactly like the training images of this dataset."""
    return preprocess_canvas(rgba_array, character_box=get_character_box(dataset))


def load_model(dataset: str):
    """Load the saved Keras model (cached, never retrained)."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {list(DATASETS)}.")
    path = model_dir(dataset) / MODEL_FILENAME
    if not path.exists():
        command = "python train_model.py" if dataset == "mnist" else f"python train_model.py --dataset {dataset}"
        raise ModelNotFoundError(f"No trained model found at {path}\nTrain it first with:  {command}")
    if dataset not in _MODEL_CACHE:
        try:
            from tensorflow.keras.models import load_model as keras_load_model

            _MODEL_CACHE[dataset] = keras_load_model(path)
        except ImportError as error:
            raise RuntimeError("TensorFlow is not installed. Run: pip install -r requirements.txt") from error
        except Exception as error:
            raise RuntimeError(f"The model file could not be loaded ({type(error).__name__}: {error}). "
                               "Re-run the training script.") from error
    return _MODEL_CACHE[dataset]


def predict_from_input(model_input: np.ndarray, model, class_names: List[str], top_k: int = TOP_K) -> Dict:
    """
    Run the CNN on an already preprocessed input of shape (1, 28, 28, 1).

    Returns: label, confidence (0-1), top (list of {label, probability}), probabilities (array).
    Confidence is the model's own output - it is NOT a guarantee that the answer is right.
    """
    probabilities = np.asarray(model.predict(model_input, verbose=0))[0].astype(float)
    if probabilities.shape[0] != len(class_names) or not np.all(np.isfinite(probabilities)):
        raise ValueError("The model returned an invalid prediction. Is the model file from a different dataset?")

    order = np.argsort(probabilities)[::-1][:top_k]
    top = [{"label": class_names[i], "probability": float(probabilities[i])} for i in order]
    return {"label": top[0]["label"], "confidence": top[0]["probability"], "top": top, "probabilities": probabilities}


def predict_image(source, dataset: str = "mnist", model=None, top_k: int = TOP_K) -> Dict:
    """
    Preprocess an image (bytes / path / PIL / drawing array) and predict its character.

    The result also contains 'preprocessed' (PreprocessResult) so callers can show what the CNN saw.
    """
    preprocessed: PreprocessResult = preprocess_upload(source, dataset)
    return _predict_preprocessed(preprocessed, dataset, model, top_k)


def predict_preprocessed(preprocessed: PreprocessResult, dataset: str = "mnist", model=None, top_k: int = TOP_K) -> Dict:
    """Predict from an already preprocessed result (used by the drawing page)."""
    return _predict_preprocessed(preprocessed, dataset, model, top_k)


def _predict_preprocessed(preprocessed: PreprocessResult, dataset: str, model, top_k: int) -> Dict:
    model = model if model is not None else load_model(dataset)
    result = predict_from_input(preprocessed.model_input, model, load_class_names(dataset), top_k)
    result["preprocessed"] = preprocessed
    result["dataset"] = dataset
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict the character in an image.")
    parser.add_argument("image", help="path to a PNG / JPG image with ONE handwritten character")
    parser.add_argument("--dataset", default="mnist", choices=list(DATASETS), help="which trained model to use")
    arguments = parser.parse_args()
    try:
        outcome = predict_image(arguments.image, arguments.dataset)
        print(f"Model     : {DATASETS[arguments.dataset]['title']} ({DATASETS[arguments.dataset]['short']})")
        print(f"Predicted : {outcome['label']}   (confidence estimate {outcome['confidence']:.1%})")
        for item in outcome["top"]:
            print(f"  {item['label']:<3} {item['probability']:6.1%}")
        for note in outcome["preprocessed"].notes:
            print(f"Note: {note}")
        print("Confidence is a model output, not a guarantee.")
    except (ModelNotFoundError, ImageValidationError, ValueError, RuntimeError) as error:
        print(f"Error: {error}")
