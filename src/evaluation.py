"""
evaluation.py - measure the model on the separate TEST set.

Macro average  = the score of every character averaged equally.
Weighted average = averaged by how many test images each character has.
"""

from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def evaluate_predictions(y_true: np.ndarray, probabilities: np.ndarray, class_names: List[str]) -> Dict:
    """Compute all metrics from true labels and predicted probabilities."""
    y_pred = probabilities.argmax(axis=1)
    labels = list(range(len(class_names)))

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0)

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_w),
        "recall_weighted": float(recall_w),
        "f1_weighted": float(f1_w),
        "test_samples": int(len(y_true)),
        "wrong_predictions": int((y_pred != y_true).sum()),
        "confusion_matrix": matrix.tolist(),
        "top_confusions": top_confusions(matrix, class_names),
        "report_text": classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                             zero_division=0, digits=3),
        "y_pred": y_pred,
    }


def top_confusions(matrix: np.ndarray, class_names: List[str], n: int = 10) -> List[Dict]:
    """The most frequent mistakes: (true character, predicted character, how often)."""
    off_diagonal = np.array(matrix, dtype=int).copy()
    np.fill_diagonal(off_diagonal, 0)
    order = np.argsort(off_diagonal, axis=None)[::-1][:n]
    result = []
    for flat_index in order:
        true_index, predicted_index = np.unravel_index(flat_index, off_diagonal.shape)
        count = int(off_diagonal[true_index, predicted_index])
        if count > 0:
            result.append({"true": class_names[true_index], "predicted": class_names[predicted_index], "count": count})
    return result


def per_class_scores(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> Dict[str, List[float]]:
    """Precision, recall and F1 for every character."""
    labels = list(range(len(class_names)))
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {"class": class_names, "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist()}
