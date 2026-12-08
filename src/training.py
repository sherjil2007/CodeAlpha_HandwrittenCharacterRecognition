"""
training.py - train the CNN with validation data and early stopping.
"""

from typing import Dict, List

import numpy as np

from src.config import BATCH_SIZE, DEFAULT_EPOCHS, EARLY_STOPPING_PATIENCE, RANDOM_STATE


def set_seeds() -> None:
    """Make runs repeatable (Python, NumPy and TensorFlow random generators)."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(RANDOM_STATE)


def train_cnn(model, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
              epochs: int = DEFAULT_EPOCHS, batch_size: int = BATCH_SIZE) -> Dict[str, List[float]]:
    """
    Train the model and return the history {loss, accuracy, val_loss, val_accuracy} per epoch.

    EarlyStopping watches the VALIDATION loss. If it does not improve for a few epochs
    the training stops and the best weights are restored - this fights overfitting.
    """
    from tensorflow.keras import callbacks

    stopper = callbacks.EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True)
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[stopper],
        verbose=2,
    )
    return {key: [float(v) for v in values] for key, values in history.history.items()}
