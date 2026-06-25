"""Classifier factory.

Each builder returns an unfitted estimator. ``class_weight`` is applied only
for the ``class_weight_balanced`` augmentation method; otherwise classifiers
are trained on (possibly resampled) data without class weighting so that the
augmentation effect is isolated.
"""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


def _xgb(balanced: bool, random_state: int, scale_pos_weight: float | None):
    from xgboost import XGBClassifier

    kwargs: dict[str, Any] = dict(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        tree_method="hist",
        random_state=random_state,
        n_jobs=1,
    )
    if balanced and scale_pos_weight is not None:
        kwargs["scale_pos_weight"] = scale_pos_weight
    return XGBClassifier(**kwargs)


def _lgbm(balanced: bool, random_state: int):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=300,
        max_depth=-1,
        num_leaves=15,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        class_weight="balanced" if balanced else None,
        random_state=random_state,
        n_jobs=1,
        verbose=-1,
    )


def build_classifier(
    name: str,
    random_state: int = 42,
    balanced: bool = False,
    scale_pos_weight: float | None = None,
):
    """Construct an unfitted classifier by name."""
    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=2000,
            class_weight="balanced" if balanced else None,
            random_state=random_state,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced" if balanced else None,
            random_state=random_state,
            n_jobs=1,
        )
    if name == "xgboost":
        return _xgb(balanced, random_state, scale_pos_weight)
    if name == "lightgbm":
        return _lgbm(balanced, random_state)
    if name == "svm_rbf":
        return SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced" if balanced else None,
            random_state=random_state,
        )
    raise ValueError(f"Unknown model: {name}")
