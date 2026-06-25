#!/usr/bin/env python
"""Single-task entrypoint. Currently supports: --task profile."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cad_synth.data import load_z_alizadeh_sani  # noqa: E402
from cad_synth.preprocessing import detect_feature_types  # noqa: E402
from cad_synth.utils import get_logger, resolve_output_paths  # noqa: E402

logger = get_logger()


def profile(label_orientation: str = "normal_positive") -> None:
    X, y, meta = load_z_alizadeh_sani(label_orientation=label_orientation)
    schema = detect_feature_types(X)
    out = resolve_output_paths({"output": {"directory": "outputs"}})
    lines = [
        "# Data Profile (quick)\n",
        f"- Records: {meta.n_records}, features: {meta.n_features}, source: {meta.source}",
        f"- Target `{meta.target_column}` counts: {meta.class_counts}",
        f"- Positive (minority) label: `{meta.positive_label}` | negative: `{meta.negative_label}`",
        f"- Numerical ({len(schema.numerical)}): {', '.join(schema.numerical)}",
        f"- Categorical ({len(schema.categorical)}): {', '.join(schema.categorical)}",
        f"- Dropped zero-variance ({len(schema.dropped)}): {', '.join(schema.dropped) or 'none'}",
        f"- Missing values total: {int(X.isna().sum().sum())}",
    ]
    text = "\n".join(lines)
    print(text)
    (out.reports / "quick_profile.md").write_text(text + "\n")
    logger.info("Wrote outputs/reports/quick_profile.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="profile", choices=["profile"])
    ap.add_argument("--label-orientation", default="normal_positive")
    args = ap.parse_args()
    if args.task == "profile":
        profile(args.label_orientation)


if __name__ == "__main__":
    main()
