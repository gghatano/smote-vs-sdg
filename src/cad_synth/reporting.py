"""Aggregation, statistical tests, figures and the markdown experiment report."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .utils import OutputPaths, get_logger  # noqa: E402

logger = get_logger()

KEY_METRICS = [
    "roc_auc", "average_precision", "balanced_accuracy", "f1", "macro_f1",
    "recall", "precision", "specificity", "mcc", "brier_score", "ece",
    "recall_at_prec_70", "recall_at_prec_80", "precision_top_20",
]
PRIMARY = "average_precision"  # PR-AUC, primary metric for minority-positive task


def _ci95(s: pd.Series) -> tuple[float, float]:
    s = s.dropna()
    if len(s) < 2:
        return (float("nan"), float("nan"))
    m, sd = s.mean(), s.std(ddof=1)
    half = 1.96 * sd / np.sqrt(len(s))
    return (m - half, m + half)


def aggregate(fold_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [m for m in KEY_METRICS if m in fold_df.columns]
    g = fold_df.groupby(["method", "model", "ratio"])
    out = []
    for (method, model, ratio), sub in g:
        row = {"method": method, "model": model, "ratio": ratio, "n_folds": len(sub)}
        for m in metrics:
            row[f"{m}_mean"] = sub[m].mean()
            row[f"{m}_std"] = sub[m].std(ddof=1)
            lo, hi = _ci95(sub[m])
            row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = lo, hi
        out.append(row)
    return pd.DataFrame(out)


def statistical_tests(fold_df: pd.DataFrame, baseline: str = "smote",
                      metrics: list[str] | None = None) -> pd.DataFrame:
    from scipy.stats import wilcoxon

    metrics = metrics or ["average_precision", "roc_auc", "balanced_accuracy", "brier_score"]
    rows = []
    # Compare at the default ratio (max available) for fair pairing.
    for model in sorted(fold_df["model"].unique()):
        md = fold_df[fold_df["model"] == model]
        if baseline not in md["method"].unique():
            continue
        ratio = md[md["method"] == baseline]["ratio"].max()
        base = md[(md["method"] == baseline) & (md["ratio"] == ratio)].set_index("fold")
        for method in sorted(md["method"].unique()):
            if method == baseline:
                continue
            mr = md[md["method"] == method]
            r2 = mr["ratio"].max()
            comp = mr[mr["ratio"] == r2].set_index("fold")
            common = base.index.intersection(comp.index)
            if len(common) < 5:
                continue
            for metric in metrics:
                if metric not in base.columns:
                    continue
                a = comp.loc[common, metric].values
                b = base.loc[common, metric].values
                diff = a - b
                try:
                    p = wilcoxon(a, b).pvalue if np.any(diff != 0) else 1.0
                except Exception:
                    p = float("nan")
                rows.append({
                    "metric": metric, "model": model, "baseline_method": baseline,
                    "compared_method": method, "mean_diff": float(np.mean(diff)),
                    "p_value": float(p), "n_folds": int(len(common)),
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _boxplot(fold_df, metric, title, path, ratio=None):
    df = fold_df.copy()
    if ratio is not None:
        df = df[(df["ratio"] == ratio) | (df["method"].isin(["none", "class_weight_balanced"]))]
    models = sorted(df["model"].unique())
    methods = list(dict.fromkeys(df["method"]))
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.6), squeeze=False)
    for ax, model in zip(axes[0], models):
        sub = df[df["model"] == model]
        data = [sub[sub["method"] == m][metric].dropna().values for m in methods]
        bp = ax.boxplot(data, tick_labels=methods, patch_artist=True, showmeans=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("#9ecae1")
        ax.set_title(f"{model}")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=90)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _topk_plot(agg, path):
    cols = [c for c in agg.columns if c.startswith("precision_top_") and c.endswith("_mean")]
    if not cols:
        return
    df = agg[agg["ratio"] == agg["ratio"].max()].copy()
    model = sorted(df["model"].unique())[0]
    df = df[df["model"] == model]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(df))
    width = 0.8 / max(1, len(cols))
    for j, c in enumerate(cols):
        ax.bar(x + j * width, df[c].values, width, label=c.replace("_mean", ""))
    ax.set_xticks(x + width * (len(cols) - 1) / 2)
    ax.set_xticklabels(df["method"].values, rotation=90)
    ax.set_ylabel("precision")
    ax.set_title(f"Precision at top-k ({model})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _dcr_plot(dcr_values, path):
    if not dcr_values:
        return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for method, vals in dcr_values.items():
        if vals:
            ax.hist(vals, bins=30, alpha=0.5, label=method, density=True)
    ax.set_xlabel("distance to closest real record (encoded space)")
    ax.set_ylabel("density")
    ax.set_title("Nearest-neighbour distance: synthetic -> real")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _calibration_plot(fold_predictions_path, fold_df, out, config, schema, X, y):
    """Reliability curves: raw probabilities per method (best model)."""
    import os

    if not os.path.exists(fold_predictions_path):
        return None
    preds = pd.read_csv(fold_predictions_path)
    # best model by primary metric
    model = (fold_df.groupby("model")[PRIMARY].mean().idxmax())
    sub = preds[preds["model"] == model]
    from sklearn.calibration import calibration_curve

    fig, ax = plt.subplots(figsize=(6.4, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfect")
    for method in list(dict.fromkeys(sub["method"])):
        d = sub[sub["method"] == method]
        if d["ratio"].nunique() > 1:
            d = d[d["ratio"] == d["ratio"].max()]
        try:
            fp, mp = calibration_curve(d["y_true"], d["y_score"], n_bins=8, strategy="uniform")
            ax.plot(mp, fp, marker="o", markersize=3, label=method, alpha=0.8)
        except Exception:
            continue
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed frequency")
    ax.set_title(f"Reliability curves (raw probs, {model})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = out.figures / "calibration_curves.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return model


def make_figures(fold_df, agg, out: OutputPaths, dcr_values, config, schema):
    ratio = fold_df["ratio"].max()
    try:
        _boxplot(fold_df, "average_precision", "PR-AUC (Average Precision) by method", out.figures / "pr_auc_boxplot.png", ratio)
        _boxplot(fold_df, "roc_auc", "ROC-AUC by method", out.figures / "roc_auc_boxplot.png", ratio)
        _boxplot(fold_df, "brier_score", "Brier score by method (lower is better)", out.figures / "brier_score_boxplot.png", ratio)
        _boxplot(fold_df, "balanced_accuracy", "Balanced accuracy by method", out.figures / "balanced_accuracy_boxplot.png", ratio)
        _topk_plot(agg, out.figures / "topk_precision.png")
        _dcr_plot(dcr_values, out.figures / "nn_distance_distribution.png")
    except Exception as exc:  # pragma: no cover
        logger.warning("figure generation issue: %s", exc)


# --------------------------------------------------------------------------- #
# Markdown report
# --------------------------------------------------------------------------- #
def _fmt(v, nd=3):
    try:
        if pd.isna(v):
            return "n/a"
        return f"{v:.{nd}f}"
    except Exception:
        return str(v)


def _best_table(agg, metric, higher_better=True, n=6):
    col = f"{metric}_mean"
    if col not in agg.columns:
        return "n/a"
    df = agg.sort_values(col, ascending=not higher_better).head(n)
    lines = [f"| {r.method} | {r.model} | {r.ratio} | {_fmt(getattr(r, col))} "
             f"(±{_fmt(getattr(r, f'{metric}_std'))}) |" for r in df.itertuples()]
    head = f"| method | model | ratio | {metric} |\n|---|---|---|---|"
    return head + "\n" + "\n".join(lines)


def _overall_summary_table(agg, metric=PRIMARY):
    """Mean over models at default ratio, ranked."""
    ratio = agg["ratio"].max()
    df = agg[(agg["ratio"] == ratio) | (agg["method"].isin(["none", "class_weight_balanced"]))]
    col = f"{metric}_mean"
    g = df.groupby("method")[col].mean().sort_values(ascending=False)
    lines = [f"| {i+1} | {m} | {_fmt(v)} |" for i, (m, v) in enumerate(g.items())]
    return "| rank | method | mean " + metric + " |\n|---|---|---|\n" + "\n".join(lines), g


def _classify_outcome(g_primary, fold_df):
    """Return the SPEC §24 interpretation pattern label."""
    order = list(g_primary.index)
    smote_rank = order.index("smote") if "smote" in order else 99
    top = order[0]
    if top == "gaussian_copula":
        return "A", "Gaussian Copula が SMOTE を上回る"
    if top in ("ctgan", "tvae"):
        return "B", "CTGAN / TVAE が SMOTE を上回る"
    if top in ("class_weight_balanced", "threshold_tuning"):
        return "D", "class_weight / threshold tuning が最良"
    if top in ("smote", "smotenc", "borderline_smote", "adasyn", "random_oversampling",
               "svm_smote", "smote_tomek", "smote_enn"):
        return "C", "SMOTE 系が最良"
    return "C", "SMOTE 系が最良"


PATTERN_TEXT = {
    "A": "小規模表形式データでは、深層生成モデルよりも軽量な統計的合成データ生成 (Gaussian Copula) の方が安定する可能性がある。",
    "B": "非線形な特徴量依存を生成モデルが捉えた可能性がある。ただし、小規模データでの記憶リスクを追加評価する必要がある。",
    "C": "小規模データでは、深層生成モデルは学習データ不足により SMOTE を安定的に上回らない可能性がある。",
    "D": "このデータでは、データ拡張よりも分類器側の不均衡対応で十分な可能性がある。",
}


def generate_report(fold_df, config, meta, schema, out: OutputPaths,
                    quality_rows=None, dcr_values=None):
    dcr_values = dcr_values or {}
    agg = aggregate(fold_df)
    agg.to_csv(out.metrics / "aggregate_metrics.csv", index=False)
    summary = agg.groupby(["method", "model"]).first().reset_index()
    summary.to_csv(out.metrics / "method_model_summary.csv", index=False)
    stats = statistical_tests(fold_df)
    stats.to_csv(out.metrics / "statistical_tests.csv", index=False)

    make_figures(fold_df, agg, out, dcr_values, config, schema)
    try:
        _calibration_plot(out.metrics / "fold_predictions.csv", fold_df, out, config, schema, None, None)
    except Exception as exc:
        logger.warning("calibration plot skipped: %s", exc)

    overall_tbl, g_primary = _overall_summary_table(agg)
    pattern, pattern_short = _classify_outcome(g_primary, fold_df)

    cv = config.get("cv", {})
    n_runs = int(cv.get("n_splits", 5)) * int(cv.get("n_repeats", 1))

    # SMOTE vs synthetic narrative
    smote_mean = float(g_primary.get("smote", float("nan")))
    def _delta(m):
        v = g_primary.get(m)
        if v is None or pd.isna(smote_mean):
            return "n/a"
        d = v - smote_mean
        return f"{v:.3f} ({'+' if d>=0 else ''}{d:.3f} vs SMOTE)"

    quality_df = pd.DataFrame(quality_rows) if quality_rows else pd.DataFrame()

    lines: list[str] = []
    A = lines.append
    A("# Experiment Report: Z-Alizadeh Sani Imbalanced Classification\n")
    A(f"*Config: `{config.get('_config_name','')}` | CV: {cv.get('n_splits')}×{cv.get('n_repeats')} "
      f"= {n_runs} folds | label orientation: **{meta.label_orientation}** "
      f"(positive = `{meta.positive_label}`, the minority class).*\n")

    A("## 1. Dataset Summary\n")
    A(f"- Records: **{meta.n_records}**, raw features: **{meta.n_features}** "
      f"(source: `{meta.source}`)")
    A(f"- Target `{meta.target_column}` class counts: {meta.class_counts}")
    A(f"- Imbalance: minority = `{meta.positive_label}`; modelled as the positive class (y=1).")
    A(f"- Feature typing: {len(schema.numerical)} numerical, {len(schema.categorical)} categorical, "
      f"{len(schema.dropped)} dropped (zero-variance: {', '.join(schema.dropped) or 'none'}).")
    A("- Missing values: dataset is essentially complete; median/most-frequent imputation is fit per fold.\n")

    A("## 2. Experimental Design\n")
    A(f"- **CV**: RepeatedStratifiedKFold, {cv.get('n_splits')} splits × {cv.get('n_repeats')} repeats "
      f"(random_state={cv.get('random_state')}).")
    A(f"- **Models**: {', '.join(config['models'])}.")
    A(f"- **Sampling methods**: {', '.join(config['sampling']['methods'])}.")
    A(f"- **Sampling ratios**: {config['sampling']['ratios']} (minority/majority after augmentation).")
    A("- **Leakage prevention**: imputation, encoding, scaling, resampling and synthetic "
      "generation are all fit **inside each training fold only**; the test fold is untouched. "
      "Synthesizers are fit on the training fold and re-used across models (never re-fit per model).\n")

    A("## 3. Main Results\n")
    A(f"Primary metric: **PR-AUC (Average Precision)** — appropriate for the minority-positive task.\n")
    A(f"**Overall ranking by mean PR-AUC (averaged over models, ratio={fold_df['ratio'].max()}):**\n")
    A(overall_tbl + "\n")
    A("**Best (method, model) by metric:**\n")
    A("Best by PR-AUC:\n\n" + _best_table(agg, "average_precision", True) + "\n")
    A("Best by Balanced Accuracy:\n\n" + _best_table(agg, "balanced_accuracy", True) + "\n")
    A("Best by Brier score (lower better):\n\n" + _best_table(agg, "brier_score", False) + "\n")
    A("Best by Recall@Precision≥0.80:\n\n" + _best_table(agg, "recall_at_prec_80", True) + "\n")
    A("\nFigures: `pr_auc_boxplot.png`, `roc_auc_boxplot.png`, `brier_score_boxplot.png`, "
      "`balanced_accuracy_boxplot.png`, `topk_precision.png`.\n")

    A("## 4. SMOTE vs Synthetic Generation\n")
    A(f"Reference SMOTE mean PR-AUC = **{_fmt(smote_mean)}**. Per-method mean PR-AUC:\n")
    for m in ["smote", "smotenc", "borderline_smote", "adasyn", "gaussian_copula", "ctgan", "tvae"]:
        if m in g_primary.index:
            A(f"- `{m}`: {_delta(m)}")
    A("")
    if not stats.empty:
        A("**Paired comparison vs SMOTE (Wilcoxon signed-rank, per fold; PR-AUC):**\n")
        s = stats[stats["metric"] == "average_precision"].sort_values("mean_diff", ascending=False)
        A("| method | model | mean_diff | p_value | n |\n|---|---|---|---|---|")
        for r in s.itertuples():
            A(f"| {r.compared_method} | {r.model} | {_fmt(r.mean_diff)} | {_fmt(r.p_value)} | {r.n_folds} |")
        A("\n*CV folds are not fully independent; treat p-values as indicative, not confirmatory.*\n")
    # failure cases
    fails = fold_df[fold_df["n_synthetic"].fillna(0) == 0]
    A(f"- Folds where an augmentation produced no synthetic rows (skipped/failed): "
      f"see `fold_metrics.csv` (n_synthetic=0 rows).\n")

    A("## 5. Synthetic Data Quality\n")
    if not quality_df.empty:
        fcols = [c for c in ["overall_quality", "column_shapes", "column_pair_trends"] if c in quality_df.columns]
        A("**Fidelity (SDMetrics, minority synthetic vs minority real, fold 0):**\n")
        A("| method | " + " | ".join(fcols) + " |")
        A("|---|" + "---|" * len(fcols))
        for r in quality_df.itertuples():
            A("| " + getattr(r, "method") + " | " +
              " | ".join(_fmt(getattr(r, c, float('nan'))) for c in fcols) + " |")
        A("")
        pcols = [c for c in ["exact_duplicate_rate", "categorical_quasi_duplicate_rate",
                             "dcr_mean", "dcr_p05", "dcr_below_threshold_rate"] if c in quality_df.columns]
        A("**Privacy / memorization proxy (NOT a formal guarantee):**\n")
        A("| method | " + " | ".join(pcols) + " |")
        A("|---|" + "---|" * len(pcols))
        for r in quality_df.itertuples():
            A("| " + getattr(r, "method") + " | " +
              " | ".join(_fmt(getattr(r, c, float('nan'))) for c in pcols) + " |")
        A("\nFigure: `nn_distance_distribution.png` (distance-to-closest-record distribution).\n")
    else:
        A("Synthetic-quality metrics were not computed for this configuration "
          "(no SDV methods, or quality disabled).\n")

    A("## 6. Calibration Analysis\n")
    A("Brier score and ECE are computed on raw model probabilities in every fold "
      "(see Main Results / boxplots). Reliability curves per method are in "
      "`calibration_curves.png`. Probabilities can additionally be recalibrated with "
      "Platt scaling / isotonic regression fit inside the training fold "
      "(`cad_synth.calibration.compare_calibration`).\n")

    A("## 7. Interpretation\n")
    A(f"- **Outcome pattern: {pattern}** — {pattern_short}.")
    A(f"  > {PATTERN_TEXT[pattern]}")
    A(f"- Top method by PR-AUC: **{g_primary.index[0]}** ({_fmt(g_primary.iloc[0])}); "
      f"SMOTE = {_fmt(smote_mean)}.")
    A("- Whether synthetic generation helped: compare the per-method deltas above. Improvements "
      "of a few thousandths of PR-AUC that fall within overlapping CIs should be read as "
      "**no reliable difference** at n=303.")
    A("- Stability: with repeated CV, prefer methods whose CI excludes the SMOTE mean.\n")

    A("## 8. Limitations\n")
    A("- Small dataset (n=303): deep generative models (CTGAN/TVAE) are data-starved; treat their "
      "results cautiously and inspect duplicate / nearest-neighbour risk.")
    A("- Class-orientation: the minority is `Normal`, not `CAD`; oversampling `Normal` does not "
      "directly improve CAD detection sensitivity.")
    A("- No formal privacy guarantee; privacy metrics are proxies only.")
    A("- Public benchmark only; **no** claim of diagnostic validity, clinical usefulness or "
      "deployability is made.\n")

    A("## 9. Next Steps\n")
    A("- Run `configs/full.yaml` (5×20 CV, full method/model grid incl. LightGBM & SVM).")
    A("- Add Borderline-SMOTE/SVM-SMOTE deltas and per-ratio sweeps (0.5 / 0.75 / 1.0).")
    A("- Add TabDDPM (optional) and compare diffusion vs copula on the same folds.")
    A("- Evaluate `cad_positive` orientation as a sensitivity analysis.\n")

    report_path = out.reports / "experiment_report.md"
    report_path.write_text("\n".join(lines))
    logger.info("Report written: %s", report_path)
    return report_path
