"""
preprocessing.py - the numeric preprocessing shared by training AND prediction.

Keeping these tiny functions in ONE place guarantees that the CNN sees images
prepared in exactly the same way when it learns and when it predicts.
"""

from typing import Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from src.config import IMAGE_SIZE, RANDOM_STATE, VALIDATION_FRACTION


def to_model_input(images: np.ndarray) -> np.ndarray:
    """
    Convert 28 x 28 grayscale images (0-255) into the CNN input format:
      * pixel values scaled to 0.0 - 1.0 (normalisation)
      * shape (n, 28, 28, 1): the last "1" is the single grayscale channel

    Accepts one image (28, 28) or a batch (n, 28, 28).
    """
    images = np.asarray(images)
    if images.ndim == 2:
        images = images[np.newaxis, ...]
    if images.ndim != 3 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected images of shape (n, {IMAGE_SIZE}, {IMAGE_SIZE}), got {images.shape}.")
    return (images.astype("float32") / 255.0)[..., np.newaxis]


def split_train_validation(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Hold back a validation part of the TRAINING data (stratified, reproducible).
    The official test set is never touched here.
    """
    return train_test_split(x, y, test_size=VALIDATION_FRACTION, random_state=RANDOM_STATE, stratify=y)
