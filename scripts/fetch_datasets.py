#!/usr/bin/env python3
"""Fetch the additional benchmark datasets and save clean local snapshots.

Run with:  uv run python scripts/fetch_datasets.py

The primary UCI host (``archive.ics.uci.edu``) and OpenML are blocked by the
egress policy of some environments, but ``raw.githubusercontent.com`` is
reachable. We therefore pull each dataset from a stable public GitHub mirror
whose row counts and class balance match the canonical UCI/Kaggle versions, and
persist a normalised CSV under ``data/raw/`` so experiments run fully offline and
reproducibly.

Saved snapshots (target column in parentheses):
  - data/raw/pima_indians_diabetes.csv   (Outcome; minority = 1 diabetes, 268/768)
  - data/raw/german_credit.csv           (credit_risk; minority = 0 bad, 300/1000)
  - data/raw/heart_disease_cleveland.csv (target; minority = 0, 138/303)
"""
from __future__ import annotations

import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

PIMA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv"
GERMAN_URL = "https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv"
HEART_URL = "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv"

PIMA_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
    "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
]


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310
        return resp.read()


def fetch_pima() -> Path:
    # Headerless CSV of 8 features + class label (0/1).
    df = pd.read_csv(io.BytesIO(_get(PIMA_URL)), header=None, names=PIMA_COLUMNS)
    out = RAW / "pima_indians_diabetes.csv"
    df.to_csv(out, index=False)
    print(f"Pima: {df.shape[0]} rows, {df.shape[1]-1} features -> {out.name} "
          f"(class balance: {df['Outcome'].value_counts().to_dict()})")
    return out


def fetch_german() -> Path:
    # Named categorical values + numeric columns; target `credit_risk` (1 good / 0 bad).
    df = pd.read_csv(io.BytesIO(_get(GERMAN_URL)))
    out = RAW / "german_credit.csv"
    df.to_csv(out, index=False)
    print(f"German credit: {df.shape[0]} rows, {df.shape[1]-1} features -> {out.name} "
          f"(class balance: {df['credit_risk'].value_counts().to_dict()})")
    return out


def fetch_heart() -> Path:
    # Cleveland-derived heart.csv (13 features + binary `target`); strip BOM.
    df = pd.read_csv(io.BytesIO(_get(HEART_URL)), encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    out = RAW / "heart_disease_cleveland.csv"
    df.to_csv(out, index=False)
    print(f"Heart disease: {df.shape[0]} rows, {df.shape[1]-1} features -> {out.name} "
          f"(class balance: {df['target'].value_counts().to_dict()})")
    return out


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    fetch_pima()
    fetch_german()
    fetch_heart()
    print("Done. Snapshots written under data/raw/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
