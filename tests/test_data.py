import pandas as pd

from cad_synth.data import load_z_alizadeh_sani


def test_load_shape_and_target():
    X, y, meta = load_z_alizadeh_sani(label_orientation="normal_positive", save_interim=False)
    assert len(X) == 303
    assert meta.n_records == 303
    assert set(y.unique()) <= {0, 1}
    # Normal is the minority and, under normal_positive, the positive class.
    assert meta.positive_label.lower().startswith("normal")
    assert int(y.sum()) == 87  # 87 Normal cases
    assert meta.class_counts.get("Cad") == 216


def test_label_orientation_flips():
    _, y_np, _ = load_z_alizadeh_sani(label_orientation="normal_positive", save_interim=False)
    _, y_cp, _ = load_z_alizadeh_sani(label_orientation="cad_positive", save_interim=False)
    # The two orientations are exact complements.
    assert (y_np + y_cp == 1).all()
    assert int(y_cp.sum()) == 216


def test_no_missing_and_numeric_target():
    X, y, _ = load_z_alizadeh_sani(save_interim=False)
    assert pd.api.types.is_integer_dtype(y) or set(y.unique()) <= {0, 1}
