"""Feature-type detection and leakage-safe preprocessing pipelines.

All transformers here are *unfitted* sklearn objects. They are fit inside each
training fold by the experiment runner (never on the full dataset).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Model families with distinct preprocessing needs.
TREE_MODELS = {"random_forest", "xgboost", "lightgbm", "catboost"}
SCALED_MODELS = {"logistic_regression", "svm_rbf"}


@dataclass
class FeatureSchema:
    numerical: list[str]
    categorical: list[str]
    dropped: list[str]

    @property
    def all_features(self) -> list[str]:
        return self.numerical + self.categorical


def detect_feature_types(
    X: pd.DataFrame, max_categorical_cardinality: int = 12
) -> FeatureSchema:
    """Split columns into numerical / categorical, dropping zero-variance ones.

    A column is categorical if it is non-numeric, OR numeric but low-cardinality
    integer-coded (e.g. binary flags DM/HTN, ordinals like Function Class). This
    matters because vanilla SMOTE would otherwise interpolate fractional values
    for these and SDV would model them as continuous.
    """
    numerical: list[str] = []
    categorical: list[str] = []
    dropped: list[str] = []

    for col in X.columns:
        s = X[col]
        nunique = s.nunique(dropna=True)
        if nunique <= 1:
            dropped.append(col)  # zero-variance, e.g. 'Exertional CP'
            continue
        if not pd.api.types.is_numeric_dtype(s):
            categorical.append(col)
            continue
        # Numeric: treat low-cardinality integer-coded columns as categorical.
        is_intlike = np.allclose(s.dropna() % 1, 0)
        if nunique <= max_categorical_cardinality and is_intlike:
            categorical.append(col)
        else:
            numerical.append(col)

    return FeatureSchema(numerical=numerical, categorical=categorical, dropped=dropped)


def build_preprocessor(
    model_name: str, schema: FeatureSchema
) -> ColumnTransformer:
    """Return an unfitted ColumnTransformer appropriate for the model family.

    Tree models: median impute numeric, most-frequent + one-hot categorical.
    Scaled models: additionally standard-scale numeric features.
    """
    scale = model_name in SCALED_MODELS

    num_steps: list = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if schema.numerical:
        transformers.append(("num", num_pipe, schema.numerical))
    if schema.categorical:
        transformers.append(("cat", cat_pipe, schema.categorical))

    return ColumnTransformer(transformers, remainder="drop")
