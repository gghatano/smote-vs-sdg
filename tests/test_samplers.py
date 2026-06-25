import pandas as pd

from cad_synth.data import load_z_alizadeh_sani
from cad_synth.preprocessing import detect_feature_types
from cad_synth.samplers import _current_ratio
from cad_synth.synthesizers import build_augmenter


def _fold():
    X, y, _ = load_z_alizadeh_sani(save_interim=False)
    X = X.drop(columns=detect_feature_types(X).dropped)
    schema = detect_feature_types(X)
    return X.iloc[:240].reset_index(drop=True), y.iloc[:240].reset_index(drop=True), schema


def test_none_is_identity():
    X, y, schema = _fold()
    aug = build_augmenter("none")
    res = aug.fit_resample(X, y, schema.categorical, schema.numerical, 1.0, 42)
    assert len(res.X_resampled) == len(X)
    assert res.synthetic_rows is None


def test_smote_balances_to_ratio():
    X, y, schema = _fold()
    aug = build_augmenter("smote")
    res = aug.fit_resample(X, y, schema.categorical, schema.numerical, 1.0, 42)
    assert _current_ratio(res.y_resampled) >= 0.99
    # raw columns preserved (no leakage of encoded/scaled features)
    assert list(res.X_resampled.columns) == list(X.columns)
    assert res.metadata.get("n_synthetic", 0) > 0


def test_smotenc_keeps_categorical_values_valid():
    X, y, schema = _fold()
    aug = build_augmenter("smotenc")
    res = aug.fit_resample(X, y, schema.categorical, schema.numerical, 1.0, 42)
    # SMOTENC must only emit categorical values already present in training data.
    for c in schema.categorical[:5]:
        allowed = set(X[c].astype(str))
        produced = set(res.X_resampled[c].astype(str))
        assert produced <= allowed


def test_gaussian_copula_appends_minority():
    X, y, schema = _fold()
    aug = build_augmenter("gaussian_copula")
    res = aug.fit_resample(X, y, schema.categorical, schema.numerical, 1.0, 42)
    assert res.synthetic_rows is not None
    assert _current_ratio(res.y_resampled) >= 0.95
    assert list(res.synthetic_rows.columns) == list(X.columns)
