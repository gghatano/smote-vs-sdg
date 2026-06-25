#!/usr/bin/env python
"""Summarize fold metrics into a compact leaderboard table."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cad_synth.reporting import aggregate, statistical_tests  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="outputs/metrics/fold_metrics.csv")
    args = ap.parse_args()
    fold_df = pd.read_csv(args.input)
    agg = aggregate(fold_df)
    ratio = fold_df["ratio"].max()
    view = agg[(agg["ratio"] == ratio) | (agg["method"].isin(["none", "class_weight_balanced"]))]
    cols = ["method", "model", "ratio", "average_precision_mean", "roc_auc_mean",
            "balanced_accuracy_mean", "brier_score_mean"]
    cols = [c for c in cols if c in view.columns]
    view = view.sort_values("average_precision_mean", ascending=False)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_rows", 200)
    print(view[cols].to_string(index=False))

    print("\n=== Mean PR-AUC by method (averaged over models) ===")
    print(view.groupby("method")["average_precision_mean"].mean().sort_values(ascending=False).to_string())

    stats = statistical_tests(fold_df)
    if not stats.empty:
        print("\n=== Paired vs SMOTE (PR-AUC) ===")
        s = stats[stats["metric"] == "average_precision"]
        print(s.to_string(index=False))


if __name__ == "__main__":
    main()
