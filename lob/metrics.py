import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


CLASS_NAMES = ("down", "stationary", "up")
CLASS_MAPPING = {str(index): name for index, name in enumerate(CLASS_NAMES)}


def compute_metrics(y_true, y_pred):
    truth, predictions = np.asarray(y_true), np.asarray(y_pred)
    if truth.ndim != 1 or predictions.ndim != 1 or truth.shape != predictions.shape or not truth.size:
        raise ValueError("y_true and y_pred must be nonempty, equal-length 1D class-ID arrays")
    if any(
        values.dtype.kind not in "iu" or not np.isin(values, [0, 1, 2]).all()
        for values in (truth, predictions)
    ):
        raise ValueError("class IDs must be integers in {0, 1, 2}")

    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, labels=[0, 1, 2], zero_division=0
    )
    return {
        "macro_f1": float(f1.mean()),
        "accuracy": float(accuracy_score(truth, predictions)),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "confusion_matrix": confusion_matrix(truth, predictions, labels=[0, 1, 2]).tolist(),
    }
