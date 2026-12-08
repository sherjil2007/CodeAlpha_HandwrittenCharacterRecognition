"""
visualization.py - every chart used by the training script and the web app.

All functions return a matplotlib Figure. Image arrays are uint8 (n, 28, 28).
"""

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

ACCENT = "#2f4858"
GOOD = "#2a9d8f"
BAD = "#d1495b"
sns.set_theme(style="whitegrid")


def _finish(fig):
    fig.tight_layout()
    return fig


def _grid_shape(count: int, columns: int):
    return int(np.ceil(count / columns)), columns


# ----------------------------------------------------------- data charts
def plot_sample_grid(images: np.ndarray, labels: np.ndarray, class_names: List[str], count: int = 25, columns: int = 5,
                     title: str = "Sample images"):
    """Grid of dataset images, each titled with its actual label."""
    count = min(count, len(images))
    rows, columns = _grid_shape(count, columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 1.5, rows * 1.7))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, image, label in zip(np.atleast_1d(axes).ravel(), images[:count], labels[:count]):
        ax.imshow(image, cmap="gray")
        ax.set_title(f"Label: {class_names[label]}", fontsize=9)
    fig.suptitle(title)
    return _finish(fig)


def plot_class_distribution(class_names: List[str], train_counts: List[int], test_counts: Optional[List[int]] = None,
                            title: str = "Class distribution"):
    """Bar chart: number of images per character."""
    fig, ax = plt.subplots(figsize=(max(7, len(class_names) * 0.28), 3.8))
    positions = np.arange(len(class_names))
    if test_counts is not None:
        width = 0.4
        ax.bar(positions - width / 2, train_counts, width, label="Training", color=ACCENT)
        ax.bar(positions + width / 2, test_counts, width, label="Testing", color=GOOD)
        ax.legend()
    else:
        ax.bar(positions, train_counts, color=ACCENT)
    ax.set_xticks(positions)
    ax.set_xticklabels(class_names, fontsize=8 if len(class_names) > 20 else 10)
    ax.set_xlabel("Character")
    ax.set_ylabel("Number of images")
    ax.set_title(title)
    return _finish(fig)


def plot_pixel_intensity(images: np.ndarray):
    """Histogram of all pixel values in the sample: most pixels are black (0), ink is bright."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.hist(images.ravel(), bins=32, color=ACCENT)
    ax.set_yscale("log")
    ax.set_xlabel("Pixel value (0 = black background, 255 = white ink)")
    ax.set_ylabel("Number of pixels (log scale)")
    ax.set_title("Pixel intensity distribution")
    return _finish(fig)


def plot_example_with_pixels(image: np.ndarray, label: str):
    """One image next to its pixel-value heat-map, to show that an image is just numbers."""
    fig, (ax_image, ax_pixels) = plt.subplots(1, 2, figsize=(8, 3.8))
    ax_image.imshow(image, cmap="gray")
    ax_image.set_title(f"Actual label: {label}")
    ax_image.axis("off")
    sns.heatmap(image, ax=ax_pixels, cmap="magma", cbar=True, xticklabels=False, yticklabels=False)
    ax_pixels.set_title("28 x 28 pixel values (0-255)")
    return _finish(fig)


# --------------------------------------------------------- training charts
def plot_accuracy(history: Dict[str, List[float]]):
    """Training and validation accuracy per epoch."""
    epochs = range(1, len(history["accuracy"]) + 1)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(epochs, history["accuracy"], marker="o", label="Training accuracy")
    ax.plot(epochs, history["val_accuracy"], marker="o", label="Validation accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training vs validation accuracy")
    ax.legend()
    return _finish(fig)


def plot_loss(history: Dict[str, List[float]]):
    """Training and validation loss per epoch."""
    epochs = range(1, len(history["loss"]) + 1)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(epochs, history["loss"], marker="o", label="Training loss")
    ax.plot(epochs, history["val_loss"], marker="o", label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training vs validation loss")
    ax.legend()
    return _finish(fig)


# -------------------------------------------------------- evaluation charts
def plot_confusion_matrix(matrix, class_names: List[str], title: str = "Confusion matrix", normalize: bool = True):
    """
    Heat-map of the confusion matrix (rows = actual, columns = predicted).
    Normalised rows show the share of each character; numbers are printed only for small class counts.
    """
    matrix = np.array(matrix, dtype=float)
    shown = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1) if normalize else matrix
    size = max(6, len(class_names) * 0.45)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    annotate = len(class_names) <= 12
    sns.heatmap(shown, annot=annotate, fmt=".2f" if normalize else ".0f", cmap="Blues", cbar=True, ax=ax,
                xticklabels=class_names, yticklabels=class_names, vmin=0, vmax=1 if normalize else None)
    ax.set_xlabel("Predicted character")
    ax.set_ylabel("Actual character")
    ax.set_title(title)
    return _finish(fig)


def plot_per_class_f1(scores: Dict[str, List[float]]):
    """Bar chart of the F1-score of every character (reveals the hardest characters)."""
    fig, ax = plt.subplots(figsize=(max(7, len(scores["class"]) * 0.28), 3.6))
    ax.bar(scores["class"], scores["f1"], color=ACCENT)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Character")
    ax.set_ylabel("F1-score")
    ax.set_title("F1-score per character")
    return _finish(fig)


def plot_predictions(images: np.ndarray, true_labels: np.ndarray, predicted: np.ndarray, confidences: np.ndarray,
                     class_names: List[str], title: str, columns: int = 5):
    """Grid of images with 'True / Predicted / confidence'; wrong predictions are red."""
    count = len(images)
    rows, columns = _grid_shape(max(count, 1), columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 1.7, rows * 2.0))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, image, true, pred, conf in zip(np.atleast_1d(axes).ravel(), images, true_labels, predicted, confidences):
        ax.imshow(image, cmap="gray")
        ax.set_title(f"True: {class_names[true]}\nPred: {class_names[pred]} ({conf:.0%})", fontsize=8,
                     color=GOOD if true == pred else BAD)
    fig.suptitle(title)
    return _finish(fig)


# ------------------------------------------------------- prediction charts
def plot_top_predictions(top: List[Dict]):
    """Horizontal bars for the top predicted characters of ONE image."""
    ordered = list(reversed(top))
    fig, ax = plt.subplots(figsize=(5.5, 2.4 + 0.3 * len(top)))
    bars = ax.barh([item["label"] for item in ordered], [item["probability"] for item in ordered], color=ACCENT)
    for bar, item in zip(bars, ordered):
        ax.text(item["probability"] + 0.01, bar.get_y() + bar.get_height() / 2, f"{item['probability']:.1%}",
                va="center", fontsize=9)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Estimated probability")
    ax.set_title("Top predictions (model estimates)")
    return _finish(fig)


def plot_preprocessing(original, processed: np.ndarray):
    """Side by side: the picture you gave, and the 28 x 28 image the CNN receives."""
    fig, (ax_original, ax_processed) = plt.subplots(1, 2, figsize=(6, 3))
    ax_original.imshow(original, cmap="gray")
    ax_original.set_title("Your image")
    ax_original.axis("off")
    ax_processed.imshow(processed, cmap="gray")
    ax_processed.set_title("What the CNN sees (28 x 28)")
    ax_processed.axis("off")
    return _finish(fig)
