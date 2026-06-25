"""Augmentation interface and SMOTE-family / baseline augmenters.

All augmenters share a common interface and operate on *raw-typed* training
data, returning raw-typed augmented data. They are fit on the training fold
only.

The shared contract (per SPEC §21)::

    class BaseAugmenter:
        name: str
        def fit_resample(X_train, y_train, categorical_columns,
                         numerical_columns, sampling_ratio, random_state)
            -> AugmentationResult
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .utils import get_logger

logger = get_logger()


@dataclass
class AugmentationResult:
    X_resampled: pd.DataFrame
    y_resampled: pd.Series
    synthetic_rows: pd.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseAugmenter:
    name: str = "base"
    #: when True the runner sets class_weight='balanced' on the classifier
    use_class_weight: bool = False

    def fit_resample(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        categorical_columns: list[str],
        numerical_columns: list[str],
        sampling_ratio: float,
        random_state: int,
    ) -> AugmentationResult:  # pragma: no cover - interface
        raise NotImplementedError


def _current_ratio(y: pd.Series) -> float:
    counts = y.value_counts()
    return counts.min() / counts.max()


def _safe_k(y: pd.Series, default: int = 5) -> int:
    n_minority = int(y.value_counts().min())
    return max(1, min(default, n_minority - 1))


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
class NoAugmenter(BaseAugmenter):
    name = "none"

    def fit_resample(self, X_train, y_train, categorical_columns,
                     numerical_columns, sampling_ratio, random_state):
        return AugmentationResult(
            X_resampled=X_train.reset_index(drop=True),
            y_resampled=y_train.reset_index(drop=True),
            synthetic_rows=None,
            metadata={"method": self.name},
        )


class ClassWeightAugmenter(NoAugmenter):
    """Identity resampling; signals the runner to use class_weight='balanced'."""

    name = "class_weight_balanced"
    use_class_weight = True


# --------------------------------------------------------------------------- #
# imbalanced-learn based augmenters
# --------------------------------------------------------------------------- #
class _ImblearnAugmenter(BaseAugmenter):
    """Wrap an imbalanced-learn sampler, handling mixed-type encode/decode."""

    name = "imblearn"

    def _make_sampler(self, sampling_ratio, random_state, k, cat_indices):  # pragma: no cover
        raise NotImplementedError

    def _encode(self, X, categorical_columns, numerical_columns):
        order = numerical_columns + categorical_columns
        mats = {}
        cat_maps: dict[str, list] = {}
        for c in numerical_columns:
            mats[c] = pd.to_numeric(X[c], errors="coerce").astype(float).values
        for c in categorical_columns:
            cats = sorted(X[c].astype(str).fillna("nan").unique())
            cat_maps[c] = cats
            lut = {v: i for i, v in enumerate(cats)}
            mats[c] = X[c].astype(str).fillna("nan").map(lut).astype(float).values
        M = np.column_stack([mats[c] for c in order]) if order else np.empty((len(X), 0))
        return M, order, cat_maps

    def _decode(self, M, order, cat_maps, categorical_columns, X_template):
        out = {}
        for j, c in enumerate(order):
            col = M[:, j]
            if c in cat_maps:
                cats = cat_maps[c]
                idx = np.clip(np.rint(col).astype(int), 0, len(cats) - 1)
                decoded = [cats[i] for i in idx]
                # cast back to original dtype where possible
                ser = pd.Series(decoded)
                orig = X_template[c]
                if pd.api.types.is_numeric_dtype(orig):
                    ser = pd.to_numeric(ser, errors="coerce")
                out[c] = ser
            else:
                out[c] = pd.Series(col)
        df = pd.DataFrame(out)
        return df[X_template.columns]

    def fit_resample(self, X_train, y_train, categorical_columns,
                     numerical_columns, sampling_ratio, random_state):
        X_train = X_train.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        meta = {"method": self.name, "requested_ratio": sampling_ratio}

        if _current_ratio(y_train) >= sampling_ratio - 1e-9:
            meta["skipped"] = "already_balanced"
            return AugmentationResult(X_train, y_train, None, meta)

        M, order, cat_maps = self._encode(X_train, categorical_columns, numerical_columns)
        cat_indices = [order.index(c) for c in categorical_columns if c in order]
        k = _safe_k(y_train)
        try:
            sampler = self._make_sampler(sampling_ratio, random_state, k, cat_indices)
            M_res, y_res = sampler.fit_resample(M, y_train.values)
        except Exception as exc:
            logger.warning("%s failed (%s); returning original fold", self.name, exc)
            meta["error"] = str(exc)
            return AugmentationResult(X_train, y_train, None, meta)

        n_orig = len(X_train)
        X_res = self._decode(M_res, order, cat_maps, categorical_columns, X_train)
        y_res = pd.Series(y_res, name="y").reset_index(drop=True)
        synth = X_res.iloc[n_orig:].reset_index(drop=True) if len(X_res) > n_orig else None
        meta["n_synthetic"] = 0 if synth is None else len(synth)
        return AugmentationResult(X_res.reset_index(drop=True), y_res, synth, meta)


class RandomOverSamplerAug(_ImblearnAugmenter):
    name = "random_oversampling"

    def _make_sampler(self, sampling_ratio, random_state, k, cat_indices):
        from imblearn.over_sampling import RandomOverSampler

        return RandomOverSampler(sampling_strategy=sampling_ratio, random_state=random_state)


class SMOTEAug(_ImblearnAugmenter):
    name = "smote"

    def _make_sampler(self, sampling_ratio, random_state, k, cat_indices):
        from imblearn.over_sampling import SMOTE

        return SMOTE(sampling_strategy=sampling_ratio, k_neighbors=k, random_state=random_state)


class SMOTENCAug(_ImblearnAugmenter):
    name = "smotenc"

    def _make_sampler(self, sampling_ratio, random_state, k, cat_indices):
        from imblearn.over_sampling import SMOTENC

        if not cat_indices:
            from imblearn.over_sampling import SMOTE

            return SMOTE(sampling_strategy=sampling_ratio, k_neighbors=k, random_state=random_state)
        return SMOTENC(
            categorical_features=cat_indices,
            sampling_strategy=sampling_ratio,
            k_neighbors=k,
            random_state=random_state,
        )


class BorderlineSMOTEAug(_ImblearnAugmenter):
    name = "borderline_smote"

    def _make_sampler(self, sampling_ratio, random_state, k, cat_indices):
        from imblearn.over_sampling import BorderlineSMOTE

        return BorderlineSMOTE(
            sampling_strategy=sampling_ratio, k_neighbors=k,
            m_neighbors=max(2, k), random_state=random_state,
        )


class SVMSMOTEAug(_ImblearnAugmenter):
    name = "svm_smote"

    def _make_sampler(self, sampling_ratio, random_state, k, cat_indices):
        from imblearn.over_sampling import SVMSMOTE

        return SVMSMOTE(
            sampling_strategy=sampling_ratio, k_neighbors=k,
            m_neighbors=max(2, k), random_state=random_state,
        )


class ADASYNAug(_ImblearnAugmenter):
    name = "adasyn"

    def _make_sampler(self, sampling_ratio, random_state, k, cat_indices):
        from imblearn.over_sampling import ADASYN

        return ADASYN(sampling_strategy=sampling_ratio, n_neighbors=k, random_state=random_state)


class SMOTETomekAug(_ImblearnAugmenter):
    name = "smote_tomek"

    def _make_sampler(self, sampling_ratio, random_state, k, cat_indices):
        from imblearn.combine import SMOTETomek
        from imblearn.over_sampling import SMOTE

        return SMOTETomek(
            sampling_strategy=sampling_ratio,
            smote=SMOTE(sampling_strategy=sampling_ratio, k_neighbors=k, random_state=random_state),
            random_state=random_state,
        )


class SMOTEENNAug(_ImblearnAugmenter):
    name = "smote_enn"

    def _make_sampler(self, sampling_ratio, random_state, k, cat_indices):
        from imblearn.combine import SMOTEENN
        from imblearn.over_sampling import SMOTE

        return SMOTEENN(
            sampling_strategy=sampling_ratio,
            smote=SMOTE(sampling_strategy=sampling_ratio, k_neighbors=k, random_state=random_state),
            random_state=random_state,
        )


_SMOTE_FAMILY = {
    c.name: c
    for c in [
        NoAugmenter, ClassWeightAugmenter, RandomOverSamplerAug, SMOTEAug, SMOTENCAug,
        BorderlineSMOTEAug, SVMSMOTEAug, ADASYNAug, SMOTETomekAug, SMOTEENNAug,
    ]
}
