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
    dataset_name: str = ""
    title: str = ""
    notes: list[str] = field(default_factory=list)


@dataclass
class DatasetSpec:
    """Declarative description of a benchmark dataset.

    ``files`` are candidate filenames under ``data/raw/`` (first match wins).
    ``target`` names the label column (auto-detected when ``None``).
    ``positive_class`` pins the positive label explicitly; when ``None`` the
    positive class is chosen from ``default_orientation`` (minority by default).
    """

    name: str
    title: str
    files: list[str]
    target: str | None = None
    positive_class: str | None = None
    default_orientation: str = "minority_positive"
    note: str = ""


# Registry of supported datasets. All ship as local snapshots under data/raw/
# (see scripts/fetch_datasets.py) so experiments run fully offline.
DATASETS: dict[str, DatasetSpec] = {
    "z_alizadeh_sani": DatasetSpec(
        name="z_alizadeh_sani",
        title="Z-Alizadeh Sani 冠動脈疾患",
        files=["z_alizadeh_sani.xlsx", "z_alizadeh_sani.csv", "Z-Alizadeh sani dataset.xlsx"],
        target=None,  # auto-detected (Cath)
        default_orientation="normal_positive",
        note="UCI id=412 相当のローカルスナップショット（患者303名, Cad 216 / Normal 87）。",
    ),
    "pima": DatasetSpec(
        name="pima",
        title="Pima Indians 糖尿病",
        files=["pima_indians_diabetes.csv"],
        target="Outcome",
        default_orientation="minority_positive",
        note="Pima Indians Diabetes（768名, 全数値8特徴量, 陽性=糖尿病 268/768）。",
    ),
    "german_credit": DatasetSpec(
        name="german_credit",
        title="German Credit 信用リスク",
        files=["german_credit.csv"],
        target="credit_risk",
        default_orientation="minority_positive",
        note="Statlog German Credit（1000件, 数値7+カテゴリ13の混在型, 少数=bad 300/1000）。",
    ),
    "heart_disease": DatasetSpec(
        name="heart_disease",
        title="Heart Disease (Cleveland)",
        files=["heart_disease_cleveland.csv"],
        target="target",
        default_orientation="minority_positive",
        note="Cleveland 由来の heart.csv（303件, 13特徴量, 少数=target 0, 138/303）。",
    ),
}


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


def _load_local_files(files: list[str]) -> tuple[pd.DataFrame | None, str | None]:
    raw = project_root() / "data" / "raw"
    for f in files:
        p = raw / f
        if p.exists():
            logger.info("Loading raw dataset from local snapshot: %s", p.name)
            if p.suffix.lower() == ".xlsx":
                return pd.read_excel(p), p.name
            # utf-8-sig transparently strips a BOM if present.
            return pd.read_csv(p, encoding="utf-8-sig"), p.name
    return None, None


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
    y_raw: pd.Series, label_orientation: str, positive_class: str | None = None
) -> tuple[pd.Series, str, str]:
    """Return ``(binary y, positive_label, negative_label)``.

    Orientation handling (binary targets):
      - explicit ``positive_class`` wins when provided;
      - ``normal_positive`` / ``cad_positive`` use CAD/Normal token detection
        (Z-Alizadeh Sani); ``normal_positive`` puts the ``Normal`` minority as
        positive;
      - ``majority_positive`` / ``minority_positive`` (default) pick the
        positive class purely by class frequency.
    """
    norm = y_raw.astype(str).str.strip()
    counts = norm.value_counts()
    uniq = list(counts.index)

    if positive_class is not None:
        positive = str(positive_class)
        negative = next((v for v in uniq if v != positive), positive)
    elif label_orientation in ("normal_positive", "cad_positive"):
        vals = {v.lower(): v for v in uniq}
        cad_label = next((o for low, o in vals.items() if low in POSITIVE_TARGET_TOKENS), None)
        normal_label = next((o for low, o in vals.items() if low in NEGATIVE_TARGET_TOKENS), None)
        if cad_label is None or normal_label is None:
            cad_label, normal_label = counts.idxmax(), counts.idxmin()
        if label_orientation == "cad_positive":
            positive, negative = cad_label, normal_label
        else:
            positive, negative = normal_label, cad_label
    elif label_orientation == "majority_positive":
        positive, negative = counts.idxmax(), counts.idxmin()
    elif label_orientation == "minority_positive":
        positive, negative = counts.idxmin(), counts.idxmax()
    else:
        raise ValueError(f"Unknown label_orientation: {label_orientation}")

    y = (norm == positive).astype(int)
    y.name = "y"
    return y, positive, negative


def load_dataset(
    name: str = "z_alizadeh_sani",
    source: str = "local",
    label_orientation: str | None = None,
    save_interim: bool = True,
) -> tuple[pd.DataFrame, pd.Series, DatasetMeta]:
    """Load a registered dataset and return ``(X, y, meta)``.

    ``y`` is binary-encoded under the resolved ``label_orientation`` (falling
    back to the dataset's ``default_orientation``). Original labels are kept in
    ``meta``. Datasets are read from local snapshots in ``data/raw/``; the
    Z-Alizadeh Sani dataset additionally falls back to ``ucimlrepo`` if no
    snapshot is present.
    """
    if name not in DATASETS:
        raise ValueError(
            f"Unknown dataset '{name}'. Registered: {', '.join(DATASETS)}."
        )
    spec = DATASETS[name]
    orientation = label_orientation or spec.default_orientation
    notes: list[str] = [spec.note] if spec.note else []

    df, fname = _load_local_files(spec.files)
    used_source = "local_snapshot" if df is not None else source
    if df is None and name == "z_alizadeh_sani":
        df = _load_raw_uci()
        used_source = "uci_ucimlrepo"

    if df is None:
        raise FileNotFoundError(
            f"Could not load dataset '{name}': no snapshot in data/raw/ "
            f"({', '.join(spec.files)}). Run scripts/fetch_datasets.py first."
        )

    df = _normalise_columns(df)
    if spec.target and spec.target in df.columns:
        target_col = spec.target
    else:
        target_col = _find_target_column(df)
    X = df.drop(columns=[target_col]).reset_index(drop=True)
    y_raw = df[target_col].reset_index(drop=True)

    y, positive, negative = _encode_label(y_raw, orientation, spec.positive_class)

    class_counts = {
        str(k): int(v)
        for k, v in y_raw.astype(str).str.strip().value_counts().items()
    }
    meta = DatasetMeta(
        target_column=target_col,
        label_orientation=orientation,
        positive_label=positive,
        negative_label=negative,
        class_counts=class_counts,
        n_records=len(X),
        n_features=X.shape[1],
        source=used_source,
        dataset_name=name,
        title=spec.title,
        notes=notes,
    )

    if save_interim:
        interim = ensure_dir(project_root() / "data" / "interim")
        snap = X.copy()
        snap[target_col] = y_raw.values
        snap["y"] = y.values
        snap.to_csv(interim / f"{name}.csv", index=False)
        logger.info("Saved interim snapshot to data/interim/%s.csv", name)

    logger.info(
        "[%s] Loaded %d records, %d features. Target '%s' | positive=%s negative=%s | counts=%s",
        name, meta.n_records, meta.n_features, target_col, positive, negative, class_counts,
    )
    return X, y, meta


def load_z_alizadeh_sani(
    source: str = "uci",
    label_orientation: str = "normal_positive",
    save_interim: bool = True,
) -> tuple[pd.DataFrame, pd.Series, DatasetMeta]:
    """Backward-compatible loader for the Z-Alizadeh Sani dataset.

    Thin wrapper over :func:`load_dataset` preserved for existing callers/tests.
    """
    return load_dataset(
        name="z_alizadeh_sani",
        source=source,
        label_orientation=label_orientation,
        save_interim=save_interim,
    )
