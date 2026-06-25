"""Cross-validation splitters.

CRITICAL: the returned splitter only yields train/test *indices*. All
resampling, synthetic generation, preprocessing, threshold tuning and
calibration must be performed inside the training fold by the runner — never
before the split.
"""
from __future__ import annotations

from typing import Any

from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold


def make_cv(config: dict[str, Any]):
    """Build a CV splitter from the ``cv`` config block."""
    cv = config.get("cv", {})
    n_splits = int(cv.get("n_splits", 5))
    n_repeats = int(cv.get("n_repeats", 10))
    random_state = int(cv.get("random_state", 42))

    if n_repeats <= 1:
        return StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
    return RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )


def fold_iter(splitter, X, y):
    """Yield (fold_index, repeat, fold_in_repeat, train_idx, test_idx)."""
    n_splits = getattr(splitter, "cvargs", {}).get("n_splits", None)
    if n_splits is None:
        n_splits = getattr(splitter, "n_splits", 5)
    for i, (tr, te) in enumerate(splitter.split(X, y)):
        repeat = i // n_splits
        fold_in_repeat = i % n_splits
        yield i, repeat, fold_in_repeat, tr, te
