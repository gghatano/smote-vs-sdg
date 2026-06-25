import numpy as np

from cad_synth.evaluation import (
    classification_metrics,
    expected_calibration_error,
    precision_at_top_k,
    recall_at_precision,
)


def test_classification_metrics_keys_and_ranges():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    score = np.clip(0.5 * y + rng.normal(0.3, 0.3, size=200), 0, 1)
    pred = (score >= 0.5).astype(int)
    m = classification_metrics(y, pred, score)
    for k in ["roc_auc", "average_precision", "f1", "balanced_accuracy",
              "recall", "precision", "specificity", "mcc", "brier_score", "ece"]:
        assert k in m
    assert 0.0 <= m["roc_auc"] <= 1.0
    assert 0.0 <= m["ece"] <= 1.0
    assert m["tp"] + m["fn"] == int(y.sum())


def test_recall_at_precision_monotone():
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    s = np.array([0.1, 0.2, 0.9, 0.8, 0.7, 0.3, 0.6, 0.4])
    r_low = recall_at_precision(y, s, 0.5)
    r_high = recall_at_precision(y, s, 0.95)
    assert r_low >= r_high  # stricter precision cannot increase achievable recall


def test_precision_at_top_k_perfect_ranking():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.2, 0.1])
    assert precision_at_top_k(y, s, 0.5) == 1.0


def test_ece_perfect_calibration_is_low():
    y = np.array([0, 1] * 50)
    s = np.where(y == 1, 0.99, 0.01)
    assert expected_calibration_error(y, s) < 0.05
