import numpy as np
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
)


def select_best_threshold_on_val(y_val: np.ndarray, val_probs: np.ndarray, min_precision: float = 0.50) -> float:
    """Selects validation threshold maximizing F1 subject to a minimum precision operational constraint."""
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
    best_thresh = 0.50
    best_f1 = -1.0

    for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
        if p >= min_precision and (p + r) > 0:
            f1 = 2 * p * r / (p + r)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = float(t)
    return round(best_thresh, 4)


def compute_metrics(y_true: np.ndarray, y_probs: np.ndarray, threshold: float) -> dict:
    """Computes full imbalance-aware metric suite and confusion matrix counts."""
    y_pred = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": float(threshold),
        "pr_auc": round(float(average_precision_score(y_true, y_probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_probs)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }