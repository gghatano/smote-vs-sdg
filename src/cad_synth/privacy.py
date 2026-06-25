"""Synthetic-data fidelity and privacy/memorization proxy metrics.

These are *proxies* on a small public benchmark — NOT formal privacy guarantees.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .utils import get_logger

logger = get_logger()


def _encode_numeric(real: pd.DataFrame, synth: pd.DataFrame,
                    categorical_columns: list[str], numerical_columns: list[str]):
    """Encode real+synth into a common numeric space (fit on real)."""
    blocks_real, blocks_synth = [], []
    num = [c for c in numerical_columns if c in real.columns]
    cat = [c for c in categorical_columns if c in real.columns]
    if num:
        sc = StandardScaler()
        r = sc.fit_transform(real[num].apply(pd.to_numeric, errors="coerce").fillna(0.0))
        s = sc.transform(synth[num].apply(pd.to_numeric, errors="coerce").fillna(0.0))
        blocks_real.append(r); blocks_synth.append(s)
    if cat:
        oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        r = oh.fit_transform(real[cat].astype(str))
        s = oh.transform(synth[cat].astype(str))
        blocks_real.append(r); blocks_synth.append(s)
    R = np.hstack(blocks_real) if blocks_real else np.empty((len(real), 0))
    S = np.hstack(blocks_synth) if blocks_synth else np.empty((len(synth), 0))
    return R, S


def privacy_metrics(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    categorical_columns: list[str],
    numerical_columns: list[str],
    dcr_threshold_quantile: float = 0.05,
) -> dict[str, Any]:
    """Duplicate rate, nearest-neighbour / distance-to-closest-record stats."""
    out: dict[str, Any] = {"n_synthetic": int(len(synth)), "n_real": int(len(real))}
    if len(synth) == 0:
        return out

    cols = [c for c in real.columns if c in synth.columns]
    real_c = real[cols].astype(str)
    synth_c = synth[cols].astype(str)

    real_keys = set(map(tuple, real_c.values))
    synth_keys = list(map(tuple, synth_c.values))
    exact_dup = sum(1 for k in synth_keys if k in real_keys)
    out["exact_duplicate_rate"] = exact_dup / len(synth)

    # categorical quasi-duplicate: identical on all categorical columns
    cat = [c for c in categorical_columns if c in cols]
    if cat:
        real_cat = set(map(tuple, real[cat].astype(str).values))
        synth_cat = list(map(tuple, synth[cat].astype(str).values))
        quasi = sum(1 for k in synth_cat if k in real_cat)
        out["categorical_quasi_duplicate_rate"] = quasi / len(synth)

    # nearest-neighbour distance in encoded space (DCR distribution)
    try:
        R, S = _encode_numeric(real, synth, categorical_columns, numerical_columns)
        nn = NearestNeighbors(n_neighbors=1).fit(R)
        dist, _ = nn.kneighbors(S)
        dcr = dist.ravel()
        # reference: real-to-real NN distances for a threshold scale
        nn_rr = NearestNeighbors(n_neighbors=2).fit(R)
        d_rr, _ = nn_rr.kneighbors(R)
        ref = d_rr[:, 1]
        thr = np.quantile(ref, dcr_threshold_quantile)
        out["dcr_mean"] = float(np.mean(dcr))
        out["dcr_median"] = float(np.median(dcr))
        out["dcr_min"] = float(np.min(dcr))
        out["dcr_p05"] = float(np.quantile(dcr, 0.05))
        out["dcr_below_threshold_rate"] = float(np.mean(dcr < thr))
        out["dcr_threshold"] = float(thr)
        out["_dcr_values"] = dcr.tolist()
    except Exception as exc:  # pragma: no cover
        logger.warning("DCR computation failed: %s", exc)
        out["dcr_error"] = str(exc)
    return out


def fidelity_metrics(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    categorical_columns: list[str],
    numerical_columns: list[str],
) -> dict[str, Any]:
    """SDMetrics quality report (column shapes + pair trends) with a fallback."""
    out: dict[str, Any] = {}
    try:
        from sdmetrics.reports.single_table import QualityReport
        from sdv.metadata import SingleTableMetadata

        cols = [c for c in real.columns if c in synth.columns]
        r, s = real[cols], synth[cols]
        md = SingleTableMetadata()
        md.detect_from_dataframe(r)
        for c in numerical_columns:
            if c in cols:
                md.update_column(c, sdtype="numerical")
        for c in categorical_columns:
            if c in cols:
                md.update_column(c, sdtype="categorical")
        report = QualityReport()
        report.generate(r, s, md.to_dict(), verbose=False)
        out["overall_quality"] = float(report.get_score())
        props = report.get_properties()
        for _, row in props.iterrows():
            out[str(row["Property"]).lower().replace(" ", "_")] = float(row["Score"])
    except Exception as exc:  # pragma: no cover
        logger.warning("SDMetrics fidelity failed (%s); using fallback", exc)
        out["fidelity_error"] = str(exc)
        out.update(_fallback_fidelity(real, synth, numerical_columns))
    return out


def _fallback_fidelity(real, synth, numerical_columns) -> dict[str, float]:
    """Simple KS-based column-shape similarity if SDMetrics is unavailable."""
    from scipy.stats import ks_2samp

    sims = []
    for c in numerical_columns:
        if c in real.columns and c in synth.columns:
            try:
                ks = ks_2samp(pd.to_numeric(real[c], errors="coerce").dropna(),
                              pd.to_numeric(synth[c], errors="coerce").dropna()).statistic
                sims.append(1.0 - ks)
            except Exception:
                pass
    return {"column_shapes": float(np.mean(sims)) if sims else float("nan")}
