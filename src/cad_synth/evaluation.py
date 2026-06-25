"""Classification, calibration and synthetic-utility metrics."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _specificity(y_true, y_pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tn / (tn + fp) if (tn + fp) else float("nan")


def recall_at_precision(y_true, y_score, min_precision: float) -> float:
    """Max recall achievable at precision >= min_precision (sweeping threshold)."""
    from sklearn.metrics import precision_recall_curve

    prec, rec, _ = precision_recall_curve(y_true, y_score)
    mask = prec >= min_precision
    return float(np.max(rec[mask])) if mask.any() else 0.0


def precision_at_top_k(y_true, y_score, k_frac: float) -> float:
    """Precision among the top-k fraction of highest-scored samples."""
    n = len(y_true)
    k = max(1, int(round(k_frac * n)))
    order = np.argsort(-np.asarray(y_score))
    top = np.asarray(y_true)[order[:k]]
    return float(np.mean(top))


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Equal-width binning ECE."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(y_prob, bins[1:-1])
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        conf = y_prob[m].mean()
        acc = y_true[m].mean()
        ece += (m.sum() / len(y_true)) * abs(acc - conf)
    return float(ece)


def calibration_curve_data(y_true, y_prob, n_bins: int = 10) -> dict[str, list[float]]:
    from sklearn.calibration import calibration_curve

    try:
        frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
        return {"mean_predicted": mean_pred.tolist(), "fraction_positive": frac_pos.tolist()}
    except Exception:
        return {"mean_predicted": [], "fraction_positive": []}


def classification_metrics(
    y_true, y_pred, y_score, config: dict[str, Any] | None = None
) -> dict[str, float]:
    config = config or {}
    topk = config.get("metrics", {}).get("topk", [0.1, 0.2, 0.3])
    rap = config.get("metrics", {}).get("recall_at_precision", [0.70, 0.80, 0.90])

    out: dict[str, float] = {}
    try:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
    except Exception:
        out["roc_auc"] = float("nan")
    out["average_precision"] = average_precision_score(y_true, y_score)
    out["f1"] = f1_score(y_true, y_pred, zero_division=0)
    out["macro_f1"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    out["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
    out["recall"] = recall_score(y_true, y_pred, zero_division=0)       # sensitivity
    out["sensitivity"] = out["recall"]
    out["precision"] = precision_score(y_true, y_pred, zero_division=0)
    out["specificity"] = _specificity(y_true, y_pred)
    try:
        out["mcc"] = matthews_corrcoef(y_true, y_pred)
    except Exception:
        out["mcc"] = float("nan")

    # Calibration on raw scores
    out["brier_score"] = brier_score_loss(y_true, y_score)
    out["ece"] = expected_calibration_error(y_true, y_score)

    for p in rap:
        out[f"recall_at_prec_{int(p*100)}"] = recall_at_precision(y_true, y_score, p)
    for k in topk:
        out[f"precision_top_{int(k*100)}"] = precision_at_top_k(y_true, y_score, k)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out["tn"], out["fp"], out["fn"], out["tp"] = int(tn), int(fp), int(fn), int(tp)
    return out
