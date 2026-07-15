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
        return f"{v:.3f}（SMOTE比 {'+' if d>=0 else ''}{d:.3f}）"

    quality_df = pd.DataFrame(quality_rows) if quality_rows else pd.DataFrame()

    lines: list[str] = []
    A = lines.append
    A("# 実験レポート: Z-Alizadeh Sani データセットの不均衡分類\n")
    A(f"*設定: `{config.get('_config_name','')}` | CV: {cv.get('n_splits')}×{cv.get('n_repeats')} "
      f"= {n_runs} folds | ラベル方向: **{meta.label_orientation}** "
      f"(正例 = `{meta.positive_label}`、少数クラス)。*\n")

    A("## 0. エグゼクティブサマリー\n")
    A(f"リーク防止の {cv.get('n_splits')}×{cv.get('n_repeats')} 反復層化CVのもとで、"
      f"{len(config['sampling']['methods'])}種類のデータ拡張戦略 × {len(config['models'])}種類の分類器を比較した。"
      f"主要指標 **PR-AUC（Average Precision）** では **{g_primary.index[0]} が1位（{_fmt(g_primary.iloc[0])}）** となり、"
      f"SMOTE（{_fmt(smote_mean)}）を基準に各手法を評価した。\n")
    A("- 総合ランキング上位: "
      + "、".join(f"`{m}`（{_fmt(v)}）" for m, v in list(g_primary.items())[:3]) + "。")
    A(f"- 判定パターン: **{pattern}** — {pattern_short}。")
    A("- 詳細な数値・統計検定・合成品質・記憶（メモライゼーション）リスクは、以降のタブ/セクションを参照。\n")

    A("## 1. データセット概要\n")
    A(f"- レコード数: **{meta.n_records}**、生の特徴量数: **{meta.n_features}** "
      f"(ソース: `{meta.source}`)")
    A(f"- ターゲット `{meta.target_column}` のクラス数: {meta.class_counts}")
    A(f"- 不均衡: 少数クラス = `{meta.positive_label}`。これを正例(y=1)としてモデル化。")
    A(f"- 特徴量型: 数値 {len(schema.numerical)} / カテゴリ {len(schema.categorical)} / "
      f"削除 {len(schema.dropped)}（分散ゼロ: {', '.join(schema.dropped) or 'なし'}）。")
    A("- 欠損値: データセットはほぼ完全。中央値/最頻値補完を fold ごとに fit する。\n")

    A("## 2. 実験設計\n")
    A(f"- **CV**: RepeatedStratifiedKFold、{cv.get('n_splits')} 分割 × {cv.get('n_repeats')} 反復 "
      f"(random_state={cv.get('random_state')})。")
    A(f"- **モデル**: {', '.join(config['models'])}。")
    A(f"- **サンプリング手法**: {', '.join(config['sampling']['methods'])}。")
    A(f"- **サンプリング比率**: {config['sampling']['ratios']}（拡張後の 少数/多数 比）。")
    A("- **リーク防止**: 補完・エンコーディング・スケーリング・リサンプリング・合成生成は、"
      "**すべて各 training fold 内でのみ** fit する。test fold は一切使用しない。"
      "合成生成器は training fold で1回学習し、モデル間で再利用する（モデルごとに再学習しない）。\n")

    A("## 3. 主要な結果\n")
    A("主要指標: **PR-AUC（Average Precision）** — 少数クラスを正例とするタスクに適切。\n")
    A(f"**平均 PR-AUC による総合ランキング（モデル平均、ratio={fold_df['ratio'].max()}）:**\n")
    A(overall_tbl + "\n")
    A("**指標別の最良 (method, model):**\n")
    A("PR-AUC による最良:\n\n" + _best_table(agg, "average_precision", True) + "\n")
    A("Balanced Accuracy による最良:\n\n" + _best_table(agg, "balanced_accuracy", True) + "\n")
    A("Brier スコアによる最良（小さいほど良い）:\n\n" + _best_table(agg, "brier_score", False) + "\n")
    A("Recall@Precision≥0.80 による最良:\n\n" + _best_table(agg, "recall_at_prec_80", True) + "\n")
    A("\n図: `pr_auc_boxplot.png`, `roc_auc_boxplot.png`, `brier_score_boxplot.png`, "
      "`balanced_accuracy_boxplot.png`, `topk_precision.png`。\n")

    A("## 4. SMOTE と合成生成の比較\n")
    A(f"基準となる SMOTE の平均 PR-AUC = **{_fmt(smote_mean)}**。手法別の平均 PR-AUC:\n")
    for m in ["smote", "smotenc", "borderline_smote", "adasyn", "gaussian_copula", "ctgan", "tvae"]:
        if m in g_primary.index:
            A(f"- `{m}`: {_delta(m)}")
    A("")
    if not stats.empty:
        A("**SMOTE とのペア比較（Wilcoxon 符号順位検定、fold 単位、PR-AUC）:**\n")
        s = stats[stats["metric"] == "average_precision"].sort_values("mean_diff", ascending=False)
        A("| method | model | mean_diff | p_value | n |\n|---|---|---|---|---|")
        for r in s.itertuples():
            A(f"| {r.compared_method} | {r.model} | {_fmt(r.mean_diff)} | {_fmt(r.p_value)} | {r.n_folds} |")
        A("\n*CV fold は完全独立ではないため、p 値は確定的ではなく示唆的なものとして扱う。*\n")
    # failure cases
    fails = fold_df[fold_df["n_synthetic"].fillna(0) == 0]
    A("- 合成行が生成されなかった（スキップ/失敗した）fold: "
      "`fold_metrics.csv` の n_synthetic=0 行を参照。\n")

    A("## 5. 合成データの品質\n")
    if not quality_df.empty:
        fcols = [c for c in ["overall_quality", "column_shapes", "column_pair_trends"] if c in quality_df.columns]
        A("**忠実度(fidelity)（SDMetrics、少数クラスの合成 vs 実データ、fold 0）:**\n")
        A("| method | " + " | ".join(fcols) + " |")
        A("|---|" + "---|" * len(fcols))
        for r in quality_df.itertuples():
            A("| " + getattr(r, "method") + " | " +
              " | ".join(_fmt(getattr(r, c, float('nan'))) for c in fcols) + " |")
        A("")
        pcols = [c for c in ["exact_duplicate_rate", "categorical_quasi_duplicate_rate",
                             "dcr_mean", "dcr_p05", "dcr_below_threshold_rate"] if c in quality_df.columns]
        A("**プライバシー / 記憶（メモライゼーション）代理指標（正式な保証ではない）:**\n")
        A("| method | " + " | ".join(pcols) + " |")
        A("|---|" + "---|" * len(pcols))
        for r in quality_df.itertuples():
            A("| " + getattr(r, "method") + " | " +
              " | ".join(_fmt(getattr(r, c, float('nan'))) for c in pcols) + " |")
        A("\n図: `nn_distance_distribution.png`（最近傍実レコードまでの距離の分布）。\n")
    else:
        A("この設定では合成品質の指標は計算されていません"
          "（SDV 手法がない、または品質評価が無効）。\n")

    A("## 6. 確率校正（キャリブレーション）\n")
    A("Brier スコアと ECE は、各 fold の生の予測確率に対して計算する"
      "（主要な結果／箱ひげ図を参照）。手法別の信頼性曲線は "
      "`calibration_curves.png` にある。確率はさらに、training fold 内で fit した "
      "Platt スケーリング / isotonic 回帰によって再校正できる"
      "（`cad_synth.calibration.compare_calibration`）。\n")

    A("## 7. 解釈\n")
    A(f"- **判定パターン: {pattern}** — {pattern_short}。")
    A(f"  > {PATTERN_TEXT[pattern]}")
    A(f"- PR-AUC による最良手法: **{g_primary.index[0]}**（{_fmt(g_primary.iloc[0])}）; "
      f"SMOTE = {_fmt(smote_mean)}。")
    A("- 合成生成が寄与したか: 上記の手法別デルタを比較する。CI が重なる範囲に収まる "
      "数千分の一程度の PR-AUC 改善は、n=303 では **信頼できる差ではない** と解釈する。")
    A("- 安定性: 反復 CV では、CI が SMOTE の平均を含まない手法を優先する。\n")

    A("## 8. 制約\n")
    A("- 小規模データ（n=303）: 深層生成モデル（CTGAN/TVAE）はデータ不足。結果は慎重に扱い、"
      "重複／最近傍リスクを点検する。")
    A("- クラス方向: 少数クラスは `CAD` ではなく `Normal`。`Normal` のオーバーサンプリングは "
      "CAD 検出感度を直接改善しない。")
    A("- 正式なプライバシー保証はない。プライバシー指標は代理に過ぎない。")
    A("- 公開ベンチマークのみ。診断的有効性・臨床的有用性・実運用可能性についての"
      "**いかなる主張も行わない**。\n")

    A("## 9. 今後のステップ\n")
    A("- `configs/full.yaml` を実行（5×20 CV、LightGBM/SVM を含む全手法・全モデルのグリッド）。")
    A("- Borderline-SMOTE/SVM-SMOTE のデルタと比率スイープ（0.5 / 0.75 / 1.0）を追加。")
    A("- TabDDPM（任意）を追加し、同一 fold で拡散モデルと copula を比較。")
    A("- 感度分析として `cad_positive` 方向も評価。\n")

    report_path = out.reports / "experiment_report.md"
    report_path.write_text("\n".join(lines))
    logger.info("Report written: %s", report_path)
    return report_path
