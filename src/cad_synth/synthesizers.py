"""SDV-based synthetic data augmenters (Gaussian Copula / CTGAN / TVAE).

Protocol (per training fold, SPEC §11.4 / §20):
1. Combine X_train + y_train (target included so the joint is learned).
2. Build SDV metadata with explicit sdtypes.
3. Fit the synthesizer on the training fold only.
4. Generate synthetic *minority* rows via rejection sampling until the target
   ratio is reached (or max attempts).
5. Append synthetic minority rows to the original training fold.

Failures (e.g. tiny folds, non-convergence) are logged and degrade gracefully
to the original fold rather than crashing the experiment.
"""
from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd

from .samplers import AugmentationResult, BaseAugmenter, _current_ratio
from .utils import get_logger

logger = get_logger()
warnings.filterwarnings("ignore", category=UserWarning, module="sdv")
warnings.filterwarnings("ignore", category=FutureWarning)

TARGET = "y"


def _build_metadata(df: pd.DataFrame, categorical_columns: list[str],
                    numerical_columns: list[str]):
    from sdv.metadata import SingleTableMetadata

    md = SingleTableMetadata()
    md.detect_from_dataframe(df)
    for c in numerical_columns:
        if c in df.columns:
            md.update_column(c, sdtype="numerical")
    for c in categorical_columns:
        if c in df.columns:
            md.update_column(c, sdtype="categorical")
    md.update_column(TARGET, sdtype="categorical")
    return md


class _SDVAugmenter(BaseAugmenter):
    name = "sdv"

    def __init__(self, synth_config: dict[str, Any] | None = None):
        self.synth_config = synth_config or {}

    def _make_synthesizer(self, metadata, random_state):  # pragma: no cover
        raise NotImplementedError

    def fit_resample(self, X_train, y_train, categorical_columns,
                     numerical_columns, sampling_ratio, random_state):
        X_train = X_train.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        meta: dict[str, Any] = {"method": self.name, "requested_ratio": sampling_ratio}

        counts = y_train.value_counts()
        if _current_ratio(y_train) >= sampling_ratio - 1e-9:
            meta["skipped"] = "already_balanced"
            return AugmentationResult(X_train, y_train, None, meta)

        minority_label = counts.idxmin()
        majority_n = int(counts.max())
        minority_n = int(counts.min())
        target_minority = int(round(sampling_ratio * majority_n))
        n_to_add = max(0, target_minority - minority_n)
        if n_to_add == 0:
            return AugmentationResult(X_train, y_train, None, meta)

        df = X_train.copy()
        df[TARGET] = y_train.astype(int).values

        try:
            metadata = _build_metadata(df, categorical_columns, numerical_columns)
            synth = self._make_synthesizer(metadata, random_state)
            t0 = time.time()
            synth.fit(df)
            meta["fit_seconds"] = round(time.time() - t0, 2)
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            logger.warning("%s fit failed (%s); returning original fold", self.name, detail)
            meta["error"] = f"fit:{detail}"
            return AugmentationResult(X_train, y_train, None, meta)

        synthetic = self._sample_minority(
            synth, minority_label, n_to_add, random_state, meta
        )
        if synthetic is None or len(synthetic) == 0:
            meta.setdefault("error", "no_minority_samples")
            return AugmentationResult(X_train, y_train, None, meta)

        synth_feat = synthetic[X_train.columns]
        X_res = pd.concat([X_train, synth_feat], ignore_index=True)
        y_res = pd.concat(
            [y_train, pd.Series([minority_label] * len(synth_feat))],
            ignore_index=True,
        )
        y_res.name = "y"
        meta["n_synthetic"] = len(synth_feat)
        return AugmentationResult(X_res, y_res, synth_feat.reset_index(drop=True), meta)

    def _sample_minority(self, synth, minority_label, n_to_add, random_state, meta):
        """Conditional sampling if supported, else rejection sampling."""
        from sdv.sampling import Condition

        # Try conditional sampling first.
        try:
            cond = Condition(num_rows=n_to_add, column_values={TARGET: int(minority_label)})
            out = synth.sample_from_conditions([cond])
            out = out[out[TARGET].astype(int) == int(minority_label)]
            if len(out) >= n_to_add:
                meta["sampling"] = "conditional"
                return out.iloc[:n_to_add].reset_index(drop=True)
        except Exception:
            pass

        # Rejection sampling.
        max_attempts = int(self.synth_config.get("max_sample_attempts", 20))
        collected = []
        got = 0
        batch = max(50, n_to_add * 3)
        for _ in range(max_attempts):
            try:
                s = synth.sample(num_rows=batch)
            except Exception as exc:
                meta["error"] = f"sample:{exc}"
                break
            s = s[s[TARGET].astype(int) == int(minority_label)]
            if len(s):
                collected.append(s)
                got += len(s)
            if got >= n_to_add:
                break
        meta["sampling"] = "rejection"
        if not collected:
            return None
        out = pd.concat(collected, ignore_index=True)
        return out.iloc[:n_to_add].reset_index(drop=True)


class GaussianCopulaAug(_SDVAugmenter):
    name = "gaussian_copula"

    def _make_synthesizer(self, metadata, random_state):
        from sdv.single_table import GaussianCopulaSynthesizer

        return GaussianCopulaSynthesizer(metadata, enforce_min_max_values=True)


class CTGANAug(_SDVAugmenter):
    name = "ctgan"

    def _make_synthesizer(self, metadata, random_state):
        from sdv.single_table import CTGANSynthesizer

        cfg = self.synth_config.get("ctgan", {})
        # CTGAN requires batch_size divisible by pac (default 10).
        bs = max(10, (int(cfg.get("batch_size", 60)) // 10) * 10)
        return CTGANSynthesizer(
            metadata,
            epochs=int(cfg.get("epochs", 300)),
            batch_size=bs,
            verbose=False,
            enforce_min_max_values=True,
        )


class TVAEAug(_SDVAugmenter):
    name = "tvae"

    def _make_synthesizer(self, metadata, random_state):
        from sdv.single_table import TVAESynthesizer

        cfg = self.synth_config.get("tvae", {})
        return TVAESynthesizer(
            metadata,
            epochs=int(cfg.get("epochs", 300)),
            batch_size=int(cfg.get("batch_size", 64)),
            enforce_min_max_values=True,
        )


class CopulaGANAug(_SDVAugmenter):
    name = "copulagan"

    def _make_synthesizer(self, metadata, random_state):
        from sdv.single_table import CopulaGANSynthesizer

        cfg = self.synth_config.get("ctgan", {})
        bs = max(10, (int(cfg.get("batch_size", 60)) // 10) * 10)
        return CopulaGANSynthesizer(
            metadata,
            epochs=int(cfg.get("epochs", 300)),
            batch_size=bs,
            verbose=False,
            enforce_min_max_values=True,
        )


_SDV_FAMILY = {
    c.name: c for c in [GaussianCopulaAug, CTGANAug, TVAEAug, CopulaGANAug]
}


def build_augmenter(name: str, synth_config: dict[str, Any] | None = None) -> BaseAugmenter:
    """Factory: construct an augmenter by method id (SMOTE-family or SDV)."""
    from .samplers import _SMOTE_FAMILY

    if name in _SMOTE_FAMILY:
        return _SMOTE_FAMILY[name]()
    if name in _SDV_FAMILY:
        return _SDV_FAMILY[name](synth_config=synth_config)
    raise ValueError(f"Unknown augmentation method: {name}")


def available_methods() -> list[str]:
    from .samplers import _SMOTE_FAMILY

    return list(_SMOTE_FAMILY) + list(_SDV_FAMILY)
