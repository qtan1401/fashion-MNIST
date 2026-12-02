"""Pure-NumPy/Pandas classification metrics, calibration, and error analysis."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import CLASS_NAMES, NUM_CLASSES


def confusion_matrix_np(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES
) -> np.ndarray:
    """Compute a (num_classes, num_classes) confusion matrix where rows=true, cols=pred."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true.astype(np.int64), y_pred.astype(np.int64)), 1)
    return cm


def classification_report_df(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> pd.DataFrame:
    """Build per-class Precision, Recall, F1, Support, and top confused class table."""
    num_classes = len(class_names)
    cm = confusion_matrix_np(y_true, y_pred, num_classes=num_classes)

    rows = []
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        support = int(cm[i, :].sum())
        pred_total = int(cm[:, i].sum())
        precision = tp / pred_total if pred_total > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        row_errors = cm[i].copy()
        row_errors[i] = 0
        top_err_idx = int(np.argmax(row_errors))
        top_err_count = int(row_errors[top_err_idx])

        rows.append(
            {
                "Class": name,
                "Support": support,
                "Correct": tp,
                "Precision": precision,
                "Recall": recall,
                "F1-Score": f1,
                "Most Confused With": class_names[top_err_idx] if top_err_count > 0 else "None",
                "Confusion Count": top_err_count,
            }
        )

    return pd.DataFrame(rows)


def compute_calibration_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> Tuple[float, pd.DataFrame]:
    """Compute Expected Calibration Error (ECE) and reliability-diagram bin stats."""
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    correct = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    n_total = len(y_true)

    for b in range(n_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)

        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(correct[mask].mean())
            ece += (count / n_total) * abs(avg_acc - avg_conf)
        else:
            avg_conf = float((low + high) / 2.0)
            avg_acc = np.nan

        rows.append(
            {
                "bin_low": float(low),
                "bin_high": float(high),
                "bin_center": float((low + high) / 2.0),
                "count": count,
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
            }
        )

    return float(ece), pd.DataFrame(rows)


def top_confused_pairs(
    cm: np.ndarray, class_names: Sequence[str] = CLASS_NAMES, top_k: int = 8
) -> List[Dict[str, Any]]:
    """Return the top-k directed misclassifications (true -> predicted)."""
    pairs = []
    n = len(class_names)
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "true_class": class_names[i],
                        "pred_class": class_names[j],
                        "count": int(cm[i, j]),
                        "rate_of_true_class": float(cm[i, j] / max(cm[i].sum(), 1)),
                    }
                )
    pairs.sort(key=lambda d: d["count"], reverse=True)
    return pairs[:top_k]


def summarize_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, Any]:
    """Compute a complete evaluation summary from predicted class probabilities."""
    y_pred = np.argmax(y_prob, axis=1)
    conf = np.max(y_prob, axis=1)
    is_correct = y_pred == y_true

    cm = confusion_matrix_np(y_true, y_pred, num_classes=len(class_names))
    report_df = classification_report_df(y_true, y_pred, class_names=class_names)
    ece, cal_df = compute_calibration_bins(y_true, y_prob, n_bins=10)

    weights = report_df["Support"].values / report_df["Support"].sum()
    macro_f1 = float(report_df["F1-Score"].mean())
    weighted_f1 = float(np.sum(report_df["F1-Score"].values * weights))

    wrong_idx = np.where(~is_correct)[0]
    wrong_sorted = wrong_idx[np.argsort(-conf[wrong_idx])]

    return {
        "accuracy": float(is_correct.mean()),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "ece": ece,
        "mean_conf_correct": float(conf[is_correct].mean()) if is_correct.any() else 0.0,
        "mean_conf_wrong": float(conf[~is_correct].mean()) if (~is_correct).any() else 0.0,
        "total_errors": int((~is_correct).sum()),
        "confusion_matrix": cm,
        "report_df": report_df,
        "calibration_df": cal_df,
        "top_confused_pairs": top_confused_pairs(cm, class_names=class_names),
        "most_confident_wrong_indices": wrong_sorted[:12].tolist(),
    }
