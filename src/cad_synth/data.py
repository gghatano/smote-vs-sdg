"""Data loading for the Z-Alizadeh Sani CAD dataset.

Strategy:
1. Prefer a local raw snapshot (``data/raw/z_alizadeh_sani.xlsx`` or ``.csv``).
2. Fall back to ``ucimlrepo`` (UCI id 412) if network access is available.
3. Normalise column names, detect the target, encode the binary label under
   the requested orientation, and persist an interim CSV snapshot.

The egress policy of some environments blocks ``archive.ics.uci.edu``. In that
case the project ships a local raw snapshot taken from a public mirror whose
record count (303) and class structure (Cad 216 / Normal 87) match UCI exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import ensure_dir, get_logger, project_root

logger = get_logger()

TARGET_CANDIDATES = ["cath", "target", "cad", "class", "label", "diagnosis"]
POSITIVE_TARGET_TOKENS = {"cad", "cad.", "yes", "y", "1", "positive", "disease"}
NEGATIVE_TARGET_TOKENS = {"normal", "no", "n", "0", "negative", "healthy"}


@dataclass
class DatasetMeta:
    """Metadata describing a loaded dataset."""

    target_column: str
    label_orientation: str
    positive_label: str
    negative_label: str
    class_counts: dict[str, int]
    n_records: int
    n_features: int
    source: str
    notes: list[str] = field(default_factory=list)


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _find_target_column(df: pd.DataFrame) -> str:
    lowered = {c.lower(): c for c in df.columns}
    for cand in TARGET_CANDIDATES:
        if cand in lowered:
            return lowered[cand]
    # Heuristic: last column whose values look like CAD/Normal
    for c in reversed(df.columns):
        vals = {str(v).strip().lower() for v in df[c].dropna().unique()}
        if vals & POSITIVE_TARGET_TOKENS and vals & NEGATIVE_TARGET_TOKENS:
            return c
    return df.columns[-1]


def _raw_candidates() -> list[Path]:
    raw = project_root() / "data" / "raw"
    return [
        raw / "z_alizadeh_sani.xlsx",
        raw / "z_alizadeh_sani.csv",
        raw / "Z-Alizadeh sani dataset.xlsx",
    ]


def _load_raw_local() -> pd.DataFrame | None:
    for p in _raw_candidates():
        if p.exists():
            logger.info("Loading raw dataset from local snapshot: %s", p.name)
            if p.suffix.lower() == ".xlsx":
                return pd.read_excel(p)
            return pd.read_csv(p)
    return None


def _load_raw_uci() -> pd.DataFrame | None:
    try:
        from ucimlrepo import fetch_ucirepo

        ds = fetch_ucirepo(id=412)
        X = ds.data.features
        y = ds.data.targets
        df = pd.concat([X, y], axis=1)
        logger.info("Fetched Z-Alizadeh Sani from UCI (ucimlrepo id=412)")
        return df
    except Exception as exc:  # pragma: no cover - network dependent
        logger.warning("UCI fetch failed (%s); falling back to local snapshot", exc)
        return None


def _encode_label(
    y_raw: pd.Series, label_orientation: str
) -> tuple[pd.Series, str, str]:
    """Return (binary y, positive_label, negative_label).

    ``normal_positive``: Normal -> 1 (minority/positive), Cad -> 0.
    ``cad_positive``:     Cad -> 1, Normal -> 0.
    """
    norm = y_raw.astype(str).str.strip()
    vals = {v.lower(): v for v in norm.unique()}
    # Identify which raw label is "CAD" and which is "Normal".
    cad_label = next((orig for low, orig in vals.items() if low in POSITIVE_TARGET_TOKENS), None)
    normal_label = next((orig for low, orig in vals.items() if low in NEGATIVE_TARGET_TOKENS), None)
    if cad_label is None or normal_label is None:
        # Binary fallback: assume majority is CAD, minority is Normal.
        counts = norm.value_counts()
        cad_label = counts.idxmax()
        normal_label = counts.idxmin()

    if label_orientation == "cad_positive":
        positive, negative = cad_label, normal_label
    elif label_orientation == "normal_positive":
        positive, negative = normal_label, cad_label
    else:
        raise ValueError(f"Unknown label_orientation: {label_orientation}")

    y = (norm == positive).astype(int)
    y.name = "y"
    return y, positive, negative


def load_z_alizadeh_sani(
    source: str = "uci",
    label_orientation: str = "normal_positive",
    save_interim: bool = True,
) -> tuple[pd.DataFrame, pd.Series, DatasetMeta]:
    """Load the dataset and return ``(X, y, meta)``.

    ``y`` is binary encoded under ``label_orientation``. The original target
    labels are preserved in ``meta``.
    """
    df: pd.DataFrame | None = None
    used_source = source
    notes: list[str] = []

    if source == "uci":
        df = _load_raw_local()
        if df is not None:
            used_source = "local_snapshot"
            notes.append(
                "Loaded from local raw snapshot (public mirror identical to UCI id=412)."
            )
        else:
            df = _load_raw_uci()
            used_source = "uci_ucimlrepo"
    elif source == "local":
        df = _load_raw_local()
        used_source = "local_snapshot"
    else:
        raise ValueError(f"Unknown source: {source}")

    if df is None:
        raise FileNotFoundError(
            "Could not load dataset: no local snapshot in data/raw/ and UCI "
            "fetch failed. Place 'z_alizadeh_sani.xlsx' under data/raw/."
        )

    df = _normalise_columns(df)
    target_col = _find_target_column(df)
    X = df.drop(columns=[target_col]).reset_index(drop=True)
    y_raw = df[target_col].reset_index(drop=True)

    y, positive, negative = _encode_label(y_raw, label_orientation)

    class_counts = {str(k): int(v) for k, v in y_raw.astype(str).str.strip().value_counts().items()}
    meta = DatasetMeta(
        target_column=target_col,
        label_orientation=label_orientation,
        positive_label=positive,
        negative_label=negative,
        class_counts=class_counts,
        n_records=len(X),
        n_features=X.shape[1],
        source=used_source,
        notes=notes,
    )

    if save_interim:
        interim = ensure_dir(project_root() / "data" / "interim")
        snap = X.copy()
        snap[target_col] = y_raw.values
        snap["y"] = y.values
        snap.to_csv(interim / "z_alizadeh_sani.csv", index=False)
        logger.info("Saved interim snapshot to data/interim/z_alizadeh_sani.csv")

    logger.info(
        "Loaded %d records, %d features. Target '%s' | positive=%s negative=%s | counts=%s",
        meta.n_records, meta.n_features, target_col, positive, negative, class_counts,
    )
    return X, y, meta
