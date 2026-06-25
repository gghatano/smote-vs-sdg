"""Shared utilities: config loading, logging, RNG seeding, paths."""
from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

try:
    from rich.logging import RichHandler

    _HAS_RICH = True
except Exception:  # pragma: no cover
    _HAS_RICH = False


def get_logger(name: str = "cad_synth") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    if _HAS_RICH:
        handler: logging.Handler = RichHandler(rich_tracebacks=False, show_path=False)
        fmt = "%(message)s"
    else:  # pragma: no cover
        handler = logging.StreamHandler()
        fmt = "%(asctime)s %(levelname)s %(message)s"
    handler.setFormatter(logging.Formatter(fmt, datefmt="%H:%M:%S"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def set_global_seed(seed: int) -> None:
    """Seed python, numpy. (Per-estimator seeds are passed explicitly.)"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def project_root() -> Path:
    # src/cad_synth/utils.py -> repo root
    return Path(__file__).resolve().parents[2]


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class OutputPaths:
    """Resolved output directory layout."""

    root: Path
    metrics: Path = field(init=False)
    figures: Path = field(init=False)
    synthetic_samples: Path = field(init=False)
    reports: Path = field(init=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.metrics = ensure_dir(self.root / "metrics")
        self.figures = ensure_dir(self.root / "figures")
        self.synthetic_samples = ensure_dir(self.root / "synthetic_samples")
        self.reports = ensure_dir(self.root / "reports")


def resolve_output_paths(config: dict[str, Any]) -> OutputPaths:
    out = config.get("output", {}).get("directory", "outputs")
    root = Path(out)
    if not root.is_absolute():
        root = project_root() / root
    return OutputPaths(root=root)
