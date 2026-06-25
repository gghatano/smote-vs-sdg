"""Probability calibration analysis (Platt / isotonic), fit inside training folds.

Calibration is evaluated as a focused side-analysis (one method x model) rather
than inside the hot per-fold loop, to keep the main experiment tractable. The
calibrator is always fit on training data only (via internal CV) — never on the
test fold.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from .evaluation import (
    calibration_curve_data,
    expected_calibration_error,
)
from .models import build_classifier
from .preprocessing import FeatureSchema, build_preprocessor
from .samplers import _current_ratio
from .synthesizers import build_augmenter
from sklearn.metrics import brier_score_loss


def compare_calibration(
    X: pd.DataFrame,
    y: pd.Series,
    schema: FeatureSchema,
    method: str,
    model_name: str,
    config: dict[str, Any],
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Return raw vs Platt vs isotonic calibration metrics for one method/model."""
    synth_cfg = config.get("synth", {})
    ratio = config.get("sampling", {}).get("default_ratio", 1.0)
    augmenter = build_augmenter(method, synth_cfg)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    results = {k: {"y_true": [], "y_score": []} for k in ["raw", "platt", "isotonic"]}

    for tr, te in skf.split(X, y):
        X_tr, y_tr = X.iloc[tr].reset_index(drop=True), y.iloc[tr].reset_index(drop=True)
        X_te, y_te = X.iloc[te].reset_index(drop=True), y.iloc[te].reset_index(drop=True)

        res = augmenter.fit_resample(
            X_tr, y_tr, schema.categorical, schema.numerical, ratio, random_state
        )
        Xa, ya = res.X_resampled, res.y_resampled
        balanced = getattr(augmenter, "use_class_weight", False)

        pre = build_preprocessor(model_name, schema)
        clf = build_classifier(model_name, random_state, balanced=balanced)
        base = Pipeline([("pre", pre), ("clf", clf)])

        base.fit(Xa, ya)
        raw = base.predict_proba(X_te)[:, 1]
        results["raw"]["y_true"].extend(y_te.tolist())
        results["raw"]["y_score"].extend(raw.tolist())

        for cal_name, cal_method in [("platt", "sigmoid"), ("isotonic", "isotonic")]:
            try:
                cal = CalibratedClassifierCV(clone(base), method=cal_method, cv=3)
                cal.fit(Xa, ya)
                p = cal.predict_proba(X_te)[:, 1]
            except Exception:
                p = raw
            results[cal_name]["y_true"].extend(y_te.tolist())
            results[cal_name]["y_score"].extend(p.tolist())

    summary: dict[str, Any] = {"method": method, "model": model_name}
    for k, d in results.items():
        yt = np.array(d["y_true"]); ys = np.array(d["y_score"])
        summary[k] = {
            "brier_score": float(brier_score_loss(yt, ys)),
            "ece": float(expected_calibration_error(yt, ys)),
            "curve": calibration_curve_data(yt, ys),
        }
    return summary
