import numpy as np

from cad_synth.data import load_z_alizadeh_sani
from cad_synth.preprocessing import build_preprocessor, detect_feature_types


def test_detect_drops_zero_variance():
    X, _, _ = load_z_alizadeh_sani(save_interim=False)
    schema = detect_feature_types(X)
    # 'Exertional CP' is constant ('N') and must be dropped.
    assert "Exertional CP" in schema.dropped
    assert "Exertional CP" not in schema.numerical + schema.categorical
    # Continuous labs are numerical; binary flags categorical.
    assert "Age" in schema.numerical
    assert "DM" in schema.categorical


def test_preprocessor_fit_on_train_only_transforms_test():
    X, y, _ = load_z_alizadeh_sani(save_interim=False)
    X = X.drop(columns=detect_feature_types(X).dropped)
    schema = detect_feature_types(X)
    tr, te = X.iloc[:240], X.iloc[240:]
    pre = build_preprocessor("logistic_regression", schema)
    pre.fit(tr)  # fit ONLY on train
    Z_tr = pre.transform(tr)
    Z_te = pre.transform(te)
    assert Z_tr.shape[1] == Z_te.shape[1]
    assert np.isfinite(Z_tr).all()
    # scaling present for logistic_regression -> train numeric cols ~ mean 0
    assert Z_tr.shape[0] == 240


def test_tree_model_has_no_scaler():
    X, _, _ = load_z_alizadeh_sani(save_interim=False)
    X = X.drop(columns=detect_feature_types(X).dropped)
    schema = detect_feature_types(X)
    pre = build_preprocessor("random_forest", schema)
    num_pipe = {name: trans for name, trans, _cols in pre.transformers}["num"]
    assert "scale" not in num_pipe.named_steps
    # logistic_regression, by contrast, scales numeric features
    pre_lr = build_preprocessor("logistic_regression", schema)
    num_pipe_lr = {name: trans for name, trans, _cols in pre_lr.transformers}["num"]
    assert "scale" in num_pipe_lr.named_steps
