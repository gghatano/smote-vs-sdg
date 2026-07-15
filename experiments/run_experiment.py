#!/usr/bin/env python
"""Main experiment runner.

Leakage-safe repeated stratified CV comparing SMOTE-family oversampling and
SDV synthetic data generation. Augmentation is performed inside each training
fold only and cached across models (a synthesizer is never re-fit per model).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cad_synth.data import load_dataset  # noqa: E402
from cad_synth.evaluation import classification_metrics  # noqa: E402
from cad_synth.models import build_classifier  # noqa: E402
from cad_synth.preprocessing import build_preprocessor, detect_feature_types  # noqa: E402
from cad_synth.privacy import fidelity_metrics, privacy_metrics  # noqa: E402
from cad_synth.reporting import generate_report  # noqa: E402
from cad_synth.samplers import _current_ratio  # noqa: E402
from cad_synth.split import make_cv  # noqa: E402
from cad_synth.synthesizers import build_augmenter  # noqa: E402
from cad_synth.utils import (  # noqa: E402
    get_logger,
    load_config,
    resolve_output_paths,
    set_global_seed,
)
from sklearn.pipeline import Pipeline

logger = get_logger()

NO_RATIO_METHODS = {"none", "class_weight_balanced"}
SDV_METHODS = {"gaussian_copula", "ctgan", "tvae", "copulagan"}


def _method_ratios(method: str, ratios: list[float]) -> list[float]:
    return [1.0] if method in NO_RATIO_METHODS else list(ratios)


def run(config_path: str) -> None:
    config = load_config(config_path)
    config["_config_name"] = Path(config_path).name
    set_global_seed(int(config.get("cv", {}).get("random_state", 42)))
    out = resolve_output_paths(config)

    ds_cfg = config.get("dataset", {})
    X, y, meta = load_dataset(
        name=ds_cfg.get("name", "z_alizadeh_sani"),
        source=ds_cfg.get("source", "local"),
        label_orientation=ds_cfg.get("label_orientation"),
    )
    schema = detect_feature_types(X)
    logger.info(
        "Features: %d numerical, %d categorical, %d dropped (%s)",
        len(schema.numerical), len(schema.categorical), len(schema.dropped),
        ", ".join(schema.dropped) or "none",
    )
    # Drop zero-variance columns up front so augmenters/synthesizers never see them.
    if schema.dropped:
        X = X.drop(columns=schema.dropped).reset_index(drop=True)

    methods = config["sampling"]["methods"]
    models = config["models"]
    ratios = config["sampling"]["ratios"]
    synth_cfg = config.get("synth", {})
    random_state = int(config.get("cv", {}).get("random_state", 42))
    save_preds = config.get("output", {}).get("save_fold_predictions", True)
    save_synth = config.get("output", {}).get("save_synthetic_samples", True)
    quality_enabled = config.get("synthetic_quality", {}).get("enabled", True)

    cv = make_cv(config)
    n_splits = int(config.get("cv", {}).get("n_splits", 5))
    splits = list(cv.split(X, y))
    n_folds = len(splits)
    logger.info("Running %d folds x %d methods x %d models", n_folds, len(methods), len(models))

    rows: list[dict] = []
    pred_rows: list[dict] = []
    quality_rows: list[dict] = []
    dcr_values: dict[str, list[float]] = {}
    t_start = time.time()

    for i, (tr, te) in enumerate(splits):
        repeat, fold = i // n_splits, i % n_splits
        X_tr, y_tr = X.iloc[tr].reset_index(drop=True), y.iloc[tr].reset_index(drop=True)
        X_te, y_te = X.iloc[te].reset_index(drop=True), y.iloc[te].reset_index(drop=True)

        for method in methods:
            augmenter = build_augmenter(method, synth_cfg)
            balanced = getattr(augmenter, "use_class_weight", False)
            for ratio in _method_ratios(method, ratios):
                t0 = time.time()
                res = augmenter.fit_resample(
                    X_tr, y_tr, schema.categorical, schema.numerical, ratio, random_state + i
                )
                aug_secs = time.time() - t0
                Xa, ya = res.X_resampled, res.y_resampled

                # Synthetic quality + sample dump on the first fold only.
                if i == 0 and res.synthetic_rows is not None and len(res.synthetic_rows):
                    if save_synth:
                        res.synthetic_rows.to_csv(
                            out.synthetic_samples / f"fold_{i}_{method}_r{ratio}.csv", index=False
                        )
                    if quality_enabled and method in SDV_METHODS and abs(ratio - 1.0) < 1e-9:
                        real_min = X_tr[y_tr == y_tr.value_counts().idxmin()]
                        fid = fidelity_metrics(real_min, res.synthetic_rows,
                                               schema.categorical, schema.numerical)
                        priv = privacy_metrics(real_min, res.synthetic_rows,
                                               schema.categorical, schema.numerical)
                        dcr_values[method] = priv.pop("_dcr_values", [])
                        quality_rows.append({"method": method, **fid, **priv})

                for model_name in models:
                    spw = None
                    if balanced and model_name == "xgboost":
                        vc = ya.value_counts()
                        spw = vc.get(0, 1) / max(1, vc.get(1, 1))
                    clf = build_classifier(model_name, random_state, balanced=balanced,
                                           scale_pos_weight=spw)
                    pre = build_preprocessor(model_name, schema)
                    pipe = Pipeline([("pre", pre), ("clf", clf)])
                    try:
                        pipe.fit(Xa, ya)
                        score = pipe.predict_proba(X_te)[:, 1]
                        pred = (score >= 0.5).astype(int)
                    except Exception as exc:
                        logger.warning("fit failed method=%s model=%s: %s", method, model_name, exc)
                        continue
                    m = classification_metrics(y_te.values, pred, score, config)
                    rows.append({
                        "fold": i, "repeat": repeat, "fold_in_repeat": fold,
                        "method": method, "model": model_name, "ratio": ratio,
                        "n_train": len(Xa), "n_synthetic": res.metadata.get("n_synthetic", 0),
                        "aug_seconds": round(aug_secs, 3), **m,
                    })
                    if save_preds:
                        for yt, ys in zip(y_te.values, score):
                            pred_rows.append({
                                "fold": i, "method": method, "model": model_name,
                                "ratio": ratio, "y_true": int(yt), "y_score": float(ys),
                            })
        if (i + 1) % max(1, n_folds // 10) == 0 or i == n_folds - 1:
            logger.info("fold %d/%d done (%.1fs elapsed)", i + 1, n_folds, time.time() - t_start)

    fold_df = pd.DataFrame(rows)
    fold_df.to_csv(out.metrics / "fold_metrics.csv", index=False)
    if save_preds and pred_rows:
        pd.DataFrame(pred_rows).to_csv(out.metrics / "fold_predictions.csv", index=False)
    if quality_rows:
        pd.DataFrame(quality_rows).to_csv(out.metrics / "synthetic_quality.csv", index=False)
    logger.info("Saved fold metrics: %d rows", len(fold_df))

    generate_report(fold_df, config, meta, schema, out,
                    quality_rows=quality_rows, dcr_values=dcr_values)
    logger.info("Done in %.1fs. Report at %s", time.time() - t_start,
                out.reports / "experiment_report.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
