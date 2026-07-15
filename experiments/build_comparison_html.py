#!/usr/bin/env python3
"""Build the unified multi-dataset comparison report (Issue #7).

Run with:  uv run python experiments/build_comparison_html.py

Reads each dataset's experiment outputs (metrics + figures) and assembles a
single self-contained, tabbed Japanese HTML report that compares the SMOTE
family against synthetic-data generation *across datasets*:

  outputs/                      -> Z-Alizadeh Sani (shipped report.yaml run)
  outputs/pima/                 -> Pima Indians Diabetes
  outputs/german_credit/        -> German Credit
  outputs/heart_disease/        -> Heart Disease (Cleveland)

Tabs: 横断比較 / <per-dataset> / 手法の解説 / エンジニアリング・前処理.

Writes:
  outputs/comparison/figures/cross_pr_auc.png   (generated grouped-bar chart)
  outputs/reports/comparison_report.html        (self-contained)

Rendering (MarkdownConverter/CSS/JS) and aggregation (reporting.py) are reused
from the existing modules so styling and statistics stay consistent.
"""
from __future__ import annotations

import base64
import glob
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import build_report_html as brh  # noqa: E402  (sibling script, reused helpers)
from cad_synth import reporting as R  # noqa: E402
from cad_synth.data import load_dataset  # noqa: E402
from cad_synth.preprocessing import detect_feature_types  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --------------------------------------------------------------------------- #
# Paths / config
# --------------------------------------------------------------------------- #
REPORTS_DIR = ROOT / "outputs" / "reports"
GLOSSARY_MD = REPORTS_DIR / "method_glossary.md"
ENGINEERING_MD = REPORTS_DIR / "engineering_notes.md"
COMPARISON_FIG_DIR = ROOT / "outputs" / "comparison" / "figures"
OUT_HTML = REPORTS_DIR / "comparison_report.html"

# (dataset key, output root, tab id, tab label)
DATASET_VIEWS: list[tuple[str, Path, str, str]] = [
    ("z_alizadeh_sani", ROOT / "outputs", "d-zali", "Z-Alizadeh Sani"),
    ("pima", ROOT / "outputs" / "pima", "d-pima", "Pima 糖尿病"),
    ("german_credit", ROOT / "outputs" / "german_credit", "d-german", "German Credit"),
    ("heart_disease", ROOT / "outputs" / "heart_disease", "d-heart", "Heart Disease"),
]

# Methods highlighted in the cross-dataset chart / summary tables.
KEY_METHODS = ["none", "smote", "smotenc", "gaussian_copula", "ctgan", "tvae"]
SDV_METHODS = ["gaussian_copula", "ctgan", "tvae"]
DATASET_NOTE = (
    "公開ベンチマークによる不均衡二値分類の手法比較（Z-Alizadeh Sani / Pima / "
    "German Credit / Heart Disease）。研究目的のみ — いかなる臨床的・実務的主張も行いません。"
)


def _fmt(v, nd=3) -> str:
    try:
        if pd.isna(v):
            return "n/a"
        return f"{v:.{nd}f}"
    except Exception:
        return str(v)


def load_figures(figdir: Path) -> dict[str, str]:
    figs: dict[str, str] = {}
    if not figdir.is_dir():
        return figs
    for path in sorted(glob.glob(str(figdir / "*.png"))):
        p = Path(path)
        try:
            figs[p.name] = f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"
        except OSError:
            continue
    return figs


# --------------------------------------------------------------------------- #
# Per-dataset summary
# --------------------------------------------------------------------------- #
def summarize_dataset(name: str, root: Path) -> dict | None:
    """Compute the comparison summary for one dataset, or None if not run yet."""
    fold_path = root / "metrics" / "fold_metrics.csv"
    if not fold_path.is_file():
        return None
    fold_df = pd.read_csv(fold_path)
    agg = R.aggregate(fold_df)
    overall_tbl, g_primary = R._overall_summary_table(agg)
    stats = R.statistical_tests(fold_df)
    pattern, pattern_short = R._classify_outcome(g_primary, fold_df)

    X, y, meta = load_dataset(name=name, save_interim=False)
    schema = detect_feature_types(X)

    quality_path = root / "metrics" / "synthetic_quality.csv"
    quality = pd.read_csv(quality_path) if quality_path.is_file() else pd.DataFrame()

    return {
        "name": name,
        "meta": meta,
        "schema": schema,
        "pos_rate": float(y.mean()),
        "agg": agg,
        "overall_tbl": overall_tbl,
        "g_primary": g_primary,
        "stats": stats,
        "pattern": pattern,
        "pattern_short": pattern_short,
        "quality": quality,
        "figures": load_figures(root / "figures"),
    }


# --------------------------------------------------------------------------- #
# Cross-dataset chart
# --------------------------------------------------------------------------- #
def make_cross_chart(summaries: list[dict], path: Path) -> str | None:
    if not summaries:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    # Matplotlib's bundled font lacks CJK glyphs, so the chart uses ASCII labels.
    ascii_labels = {
        "z_alizadeh_sani": "Z-Alizadeh Sani", "pima": "Pima",
        "german_credit": "German Credit", "heart_disease": "Heart Disease",
    }
    labels = [ascii_labels.get(s["name"], s["name"]) for s in summaries]
    methods = [m for m in KEY_METHODS
               if any(m in s["g_primary"].index for s in summaries)]
    import numpy as np

    x = np.arange(len(summaries))
    width = 0.8 / max(1, len(methods))
    fig, ax = plt.subplots(figsize=(1.9 * len(summaries) + 3, 4.8))
    for j, m in enumerate(methods):
        vals = [float(s["g_primary"].get(m, float("nan"))) for s in summaries]
        ax.bar(x + j * width, vals, width, label=m)
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("mean PR-AUC (Average Precision)")
    ax.set_title("Mean PR-AUC by method across datasets")
    ax.legend(ncol=len(methods), fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return f"data:image/png;base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


# --------------------------------------------------------------------------- #
# Markdown builders
# --------------------------------------------------------------------------- #
def overview_markdown(summaries: list[dict], chart_uri: str | None) -> str:
    lines: list[str] = []
    A = lines.append
    A("# SMOTE vs 合成データ生成 — 複数データセット横断比較\n")
    A("同一の実験設計（リーク防止 5×5 反復層化CV・9手法・3モデル・主要指標 PR-AUC）を、"
      "性質の異なる4つの不均衡二値分類データセットに適用し、"
      "**SMOTE 系オーバーサンプリングと合成データ生成（Gaussian Copula / CTGAN / TVAE）の優劣が"
      "データセットによってどう変わるか**を比較する。\n")

    A("## データセット一覧\n")
    A("| データセット | n | 特徴量 | 少数クラス（率） | 数値/カテゴリ |")
    A("|---|---|---|---|---|")
    for s in summaries:
        m = s["meta"]; sch = s["schema"]
        A(f"| {m.title} | {m.n_records} | {m.n_features} | "
          f"`{m.positive_label}`（{s['pos_rate']*100:.1f}%） | "
          f"{len(sch.numerical)} / {len(sch.categorical)} |")
    A("")
    A("> Z-Alizadeh Sani の完全な単体レポート（全項目・エグゼクティブサマリー・全図）は "
      "[詳細レポート](z_alizadeh_sani.html) を参照。\n")

    if chart_uri:
        A("下図は主要手法の平均 PR-AUC をデータセット横断で並べたもの（cross_pr_auc.png）。\n")

    A("## 手法別の平均 PR-AUC（データセット横断）\n")
    header = "| 手法 | " + " | ".join(s["meta"].title for s in summaries) + " |"
    A(header)
    A("|---|" + "---|" * len(summaries))
    all_methods: list[str] = []
    for s in summaries:
        for mth in s["g_primary"].index:
            if mth not in all_methods:
                all_methods.append(mth)
    # keep a stable, readable ordering
    order = [m for m in [
        "tvae", "ctgan", "gaussian_copula", "smote", "smotenc", "borderline_smote",
        "adasyn", "class_weight_balanced", "none",
    ] if m in all_methods] + [m for m in all_methods if m not in [
        "tvae", "ctgan", "gaussian_copula", "smote", "smotenc", "borderline_smote",
        "adasyn", "class_weight_balanced", "none"]]
    # best per dataset (for bolding)
    best_per = {s["meta"].title: (s["g_primary"].idxmax() if len(s["g_primary"]) else None)
                for s in summaries}
    for mth in order:
        cells = []
        for s in summaries:
            v = s["g_primary"].get(mth)
            txt = _fmt(v)
            if best_per.get(s["meta"].title) == mth and txt != "n/a":
                txt = f"**{txt}**"
            cells.append(txt)
        A(f"| `{mth}` | " + " | ".join(cells) + " |")
    A("\n*各列の最良手法を太字で示す。*\n")

    A("## SMOTE vs 合成生成: データセット別の要点\n")
    for s in summaries:
        g = s["g_primary"]
        smote_v = g.get("smote", float("nan"))
        best_sdv = max(
            ((m, g.get(m, float("nan"))) for m in SDV_METHODS if m in g.index),
            key=lambda t: (t[1] if pd.notna(t[1]) else -1), default=(None, float("nan")),
        )
        top = g.index[0] if len(g) else "n/a"
        beat = (pd.notna(best_sdv[1]) and pd.notna(smote_v) and best_sdv[1] > smote_v)
        verdict = (f"合成生成の最良 `{best_sdv[0]}`（{_fmt(best_sdv[1])}）が "
                   f"SMOTE（{_fmt(smote_v)}）を{'上回る' if beat else '上回らない'}") \
            if best_sdv[0] else "合成生成なし"
        A(f"- **{s['meta'].title}**: 最良手法 `{top}`（{_fmt(g.iloc[0]) if len(g) else 'n/a'}）／{verdict}。"
          f" 判定パターン **{s['pattern']}**（{s['pattern_short']}）。")
    A("")
    A("> 記憶（メモライゼーション）リスク: 深層生成モデル（特に TVAE）が SMOTE を上回る場合でも、"
      "小規模データでは実レコードの準重複によって利得が水増しされることがある。各データセットタブの"
      "「合成品質（DCR）」を併せて参照。\n")
    return "\n".join(lines)


def dataset_markdown(s: dict) -> str:
    m = s["meta"]; sch = s["schema"]; g = s["g_primary"]
    lines: list[str] = []
    A = lines.append
    A(f"# {m.title}\n")
    A(f"- レコード数: **{m.n_records}**、特徴量: **{m.n_features}**"
      f"（数値 {len(sch.numerical)} / カテゴリ {len(sch.categorical)}"
      f"{('、削除 ' + str(len(sch.dropped))) if sch.dropped else ''}）")
    A(f"- ターゲット `{m.target_column}`、正例（少数クラス）= `{m.positive_label}`"
      f"（{s['pos_rate']*100:.1f}%）／クラス数 {m.class_counts}")
    A(f"- 判定パターン: **{s['pattern']}** — {s['pattern_short']}\n")

    A("## 総合ランキング（平均 PR-AUC）\n")
    A(s["overall_tbl"] + "\n")

    smote_v = g.get("smote", float("nan"))
    A("## SMOTE と合成生成の比較\n")
    A(f"基準 SMOTE の平均 PR-AUC = **{_fmt(smote_v)}**。手法別の SMOTE 比:\n")
    for mth in ["smotenc", "borderline_smote", "adasyn", "gaussian_copula", "ctgan", "tvae"]:
        if mth in g.index:
            d = g.get(mth) - smote_v if pd.notna(smote_v) else float("nan")
            A(f"- `{mth}`: {_fmt(g.get(mth))}（SMOTE比 {'+' if pd.notna(d) and d>=0 else ''}{_fmt(d)}）")
    A("")
    stats = s["stats"]
    if not stats.empty:
        sub = stats[stats["metric"] == "average_precision"].sort_values("mean_diff", ascending=False)
        A("**SMOTE とのペア比較（Wilcoxon 符号順位検定、fold 単位、PR-AUC）:**\n")
        A("| method | model | mean_diff | p_value | n |")
        A("|---|---|---|---|---|")
        for r in sub.itertuples():
            A(f"| {r.compared_method} | {r.model} | {_fmt(r.mean_diff)} | {_fmt(r.p_value)} | {r.n_folds} |")
        A("\n*CV fold は完全独立ではないため、p 値は示唆的に扱う。*\n")

    q = s["quality"]
    if not q.empty:
        fcols = [c for c in ["overall_quality", "column_shapes", "column_pair_trends"] if c in q.columns]
        pcols = [c for c in ["exact_duplicate_rate", "categorical_quasi_duplicate_rate",
                             "dcr_mean", "dcr_p05", "dcr_below_threshold_rate"] if c in q.columns]
        A("## 合成品質（忠実度 / 記憶リスク）\n")
        if fcols:
            A("忠実度(fidelity)（SDMetrics, fold 0）:\n")
            A("| method | " + " | ".join(fcols) + " |")
            A("|---|" + "---|" * len(fcols))
            for r in q.itertuples():
                A("| " + getattr(r, "method") + " | "
                  + " | ".join(_fmt(getattr(r, c, float('nan'))) for c in fcols) + " |")
            A("")
        if pcols:
            A("プライバシー / 記憶（メモライゼーション）代理指標（DCR ほか、正式な保証ではない）:\n")
            A("| method | " + " | ".join(pcols) + " |")
            A("|---|" + "---|" * len(pcols))
            for r in q.itertuples():
                A("| " + getattr(r, "method") + " | "
                  + " | ".join(_fmt(getattr(r, c, float('nan'))) for c in pcols) + " |")
            A("")

    figs = s["figures"]
    key_figs = [f for f in ["pr_auc_boxplot.png", "roc_auc_boxplot.png",
                            "brier_score_boxplot.png", "nn_distance_distribution.png"] if f in figs]
    if key_figs:
        A("## 主要な図\n")
        # Filenames are inlined as images by MarkdownConverter (figures dict).
        A("図: " + ", ".join(key_figs) + "。")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Page assembly
# --------------------------------------------------------------------------- #
def build_page(summaries: list[dict], chart_uri: str | None) -> str:
    buttons: list[str] = []
    panels: list[str] = []
    state = {"first": True}

    def add_panel(tab_id: str, label: str, body_html: str) -> None:
        active = " active" if state["first"] else ""
        sel = "true" if state["first"] else "false"
        tabindex = "0" if state["first"] else "-1"
        buttons.append(
            f'<button class="tab-btn{active}" role="tab" id="tab-{tab_id}" '
            f'aria-controls="panel-{tab_id}" aria-selected="{sel}" '
            f'tabindex="{tabindex}" data-target="panel-{tab_id}">{html.escape(label)}</button>'
        )
        panels.append(
            f'<section class="panel{active}" role="tabpanel" id="panel-{tab_id}" '
            f'aria-labelledby="tab-{tab_id}"><div class="article">{body_html}</div></section>'
        )
        state["first"] = False

    # Overview tab (cross-dataset chart inlined via the figures dict).
    overview_figs = {"cross_pr_auc.png": chart_uri} if chart_uri else {}
    add_panel("overview", "横断比較",
              brh.MarkdownConverter(overview_figs).convert(overview_markdown(summaries, chart_uri)))

    # One tab per dataset (figures inlined via that dataset's figure dict).
    for s in summaries:
        view = next(v for v in DATASET_VIEWS if v[0] == s["name"])
        conv = brh.MarkdownConverter(s["figures"])
        add_panel(view[2], view[3], conv.convert(dataset_markdown(s)))

    # Reused reference tabs.
    if GLOSSARY_MD.is_file():
        add_panel("methods", "手法の解説",
                  brh.MarkdownConverter({}).convert(GLOSSARY_MD.read_text(encoding="utf-8")))
    if ENGINEERING_MD.is_file():
        add_panel("engineering", "エンジニアリング・前処理",
                  brh.MarkdownConverter({}).convert(ENGINEERING_MD.read_text(encoding="utf-8")))

    tablist = ('<div class="tabs-bar" role="tablist" aria-label="レポートのセクション">'
               + "\n".join(buttons) + "</div>")
    title = "SMOTE vs 合成データ生成 — 複数データセット比較"
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{brh.CSS}</style>
</head>
<body>
<header class="banner">
  <div class="banner-inner">
    <h1>{html.escape(title)}</h1>
    <p class="subtitle">{html.escape(DATASET_NOTE)}</p>
  </div>
</header>
<div class="shell">
  <div id="report">
    {tablist}
    {"".join(panels)}
  </div>
</div>
<footer class="report-footer">
  <div>各データセットの <code>outputs/&lt;dataset&gt;/metrics</code> から生成</div>
  <div class="note">{html.escape(DATASET_NOTE)}</div>
</footer>
<script>{brh.JS}</script>
</body>
</html>
"""


def main() -> int:
    summaries: list[dict] = []
    for name, root, _tab, _label in DATASET_VIEWS:
        s = summarize_dataset(name, root)
        if s is None:
            print(f"  skip {name}: no fold_metrics.csv under {root}")
            continue
        summaries.append(s)
        print(f"  loaded {name}: best={s['g_primary'].index[0]} "
              f"({_fmt(s['g_primary'].iloc[0])}), pattern={s['pattern']}")
    if not summaries:
        raise SystemExit("No dataset outputs found. Run the experiments first.")

    chart_uri = make_cross_chart(summaries, COMPARISON_FIG_DIR / "cross_pr_auc.png")
    page = build_page(summaries, chart_uri)
    OUT_HTML.write_text(page, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes) for {len(summaries)} dataset(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
