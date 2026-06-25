# Experiment Report: Z-Alizadeh Sani Imbalanced Classification

*Config: `report.yaml` | CV: 5×5 = 25 folds | label orientation: **normal_positive** (positive = `Normal`, the minority class).*

## 0. Executive Summary

**Headline:** Among 9 augmentation strategies × 3 classifiers under leakage-safe 5×5
repeated stratified CV (675 fold evaluations), **TVAE ranked #1 by PR-AUC (0.854),
ahead of SMOTE (0.831) and a strong no-augmentation baseline (0.845)** — but
**TVAE's edge is confounded by memorization** and should be read with caution.

Key findings (all numbers from `outputs/metrics/`):

1. **TVAE wins on utility, but partly by copying real records.** TVAE beats SMOTE on
   PR-AUC for all three models (paired Wilcoxon p = 1.6e-4 LR, 0.026 RF, 0.019 XGB).
   However its synthetic minority rows are the *least* private: distance-to-closest-record
   mean = **3.84** (vs 6.17 for Gaussian Copula, 7.03 for CTGAN), **39% of TVAE rows fall
   below the DCR threshold**, and **55% are categorical quasi-duplicates** of a real patient.
   The apparent gain is therefore inflated by near-duplication of training data — exactly the
   small-data memorization risk hypothesised in H3.
2. **Augmentation barely beats doing nothing.** `none` ranks #2 (0.845). The data is already
   fairly separable (ROC-AUC ≈ 0.93), so resampling the `Normal` minority adds little. At
   n=303, a well-regularised baseline is hard to beat *reliably and safely*.
3. **Gaussian Copula did NOT beat SMOTE** (0.820 < 0.831), contradicting the prior expectation
   (H2). It is the *most honest* generator (0 exact/0 quasi-duplicates, highest DCR 6.17) and is
   competitive on **balanced accuracy** (best single cell: GC + random_forest = 0.851), but its
   PR-AUC utility is lower; paired tests show no significant difference vs SMOTE for RF/XGB and a
   *loss* for logistic regression.
4. **CTGAN is clearly worst** (0.782), significantly below SMOTE for every model — a textbook
   case of a deep GAN being data-starved at n=303.
5. **SMOTE-family methods cluster near the baseline**; `smotenc` (mixed-type aware) is the best of
   them (0.843) and the safest "real" improvement signal.

**Bottom line (nuanced Pattern B → C):** The single method that statistically outperforms SMOTE
(TVAE) does so partly through memorization, while the *safe* generators (Gaussian Copula, CTGAN)
do **not** beat SMOTE. The defensible conclusion for this dataset is that **at n=303, synthetic
generation does not deliver a clean, safe win over SMOTE or even over no augmentation** — the
utility/fidelity/privacy trade-off (H4) dominates. Use `smotenc` or `class_weight` for a simple,
safe baseline; treat TVAE's headline number as memorization-confounded, not a clinical signal.

> 日本語要約: 9手法×3分類器・リーク防止5×5 CV（計675評価）で **PR-AUC 最良は TVAE (0.854)**。
> ただし TVAE は合成行の **DCR が最小(3.84)・39%が閾値内・カテゴリ準重複55%** と実データを強く
> 「記憶」しており、利得は記憶バイアスで水増しされている可能性が高い。**Gaussian Copula(0.820) は
> SMOTE(0.831) を上回らず**（H2は不成立）、安全だが utility は劣る。**CTGAN(0.782) は全モデルで
> 最下位**。無拡張(0.845)も強く、n=303 では合成生成が SMOTE / 無拡張に対して明確かつ安全な優位を
> もたらすとは言えない（utility と fidelity/privacy のトレードオフが支配的）。実務的には smotenc /
> class_weight が安全な選択。

## 1. Dataset Summary

- Records: **303**, raw features: **55** (source: `local_snapshot`)
- Target `Cath` class counts: {'Cad': 216, 'Normal': 87}
- Imbalance: minority = `Normal`; modelled as the positive class (y=1).
- Feature typing: 20 numerical, 34 categorical, 1 dropped (zero-variance: Exertional CP).
- Missing values: dataset is essentially complete; median/most-frequent imputation is fit per fold.

## 2. Experimental Design

- **CV**: RepeatedStratifiedKFold, 5 splits × 5 repeats (random_state=42).
- **Models**: logistic_regression, random_forest, xgboost.
- **Sampling methods**: none, class_weight_balanced, smote, smotenc, borderline_smote, adasyn, gaussian_copula, ctgan, tvae.
- **Sampling ratios**: [1.0] (minority/majority after augmentation).
- **Leakage prevention**: imputation, encoding, scaling, resampling and synthetic generation are all fit **inside each training fold only**; the test fold is untouched. Synthesizers are fit on the training fold and re-used across models (never re-fit per model).

## 3. Main Results

Primary metric: **PR-AUC (Average Precision)** — appropriate for the minority-positive task.

**Overall ranking by mean PR-AUC (averaged over models, ratio=1.0):**

| rank | method | mean average_precision |
|---|---|---|
| 1 | tvae | 0.854 |
| 2 | none | 0.845 |
| 3 | smotenc | 0.843 |
| 4 | class_weight_balanced | 0.842 |
| 5 | smote | 0.831 |
| 6 | adasyn | 0.830 |
| 7 | borderline_smote | 0.828 |
| 8 | gaussian_copula | 0.820 |
| 9 | ctgan | 0.782 |

**Best (method, model) by metric:**

Best by PR-AUC:

| method | model | ratio | average_precision |
|---|---|---|---|
| tvae | random_forest | 1.0 | 0.863 (±0.070) |
| tvae | logistic_regression | 1.0 | 0.860 (±0.068) |
| none | logistic_regression | 1.0 | 0.855 (±0.068) |
| none | random_forest | 1.0 | 0.852 (±0.075) |
| smotenc | logistic_regression | 1.0 | 0.851 (±0.072) |
| class_weight_balanced | logistic_regression | 1.0 | 0.850 (±0.073) |

Best by Balanced Accuracy:

| method | model | ratio | balanced_accuracy |
|---|---|---|---|
| gaussian_copula | random_forest | 1.0 | 0.851 (±0.050) |
| class_weight_balanced | random_forest | 1.0 | 0.851 (±0.061) |
| adasyn | random_forest | 1.0 | 0.849 (±0.053) |
| class_weight_balanced | logistic_regression | 1.0 | 0.844 (±0.048) |
| smotenc | logistic_regression | 1.0 | 0.843 (±0.048) |
| smote | random_forest | 1.0 | 0.841 (±0.048) |

Best by Brier score (lower better):

| method | model | ratio | brier_score |
|---|---|---|---|
| tvae | logistic_regression | 1.0 | 0.098 (±0.030) |
| none | logistic_regression | 1.0 | 0.099 (±0.029) |
| smotenc | logistic_regression | 1.0 | 0.102 (±0.031) |
| tvae | random_forest | 1.0 | 0.103 (±0.019) |
| tvae | xgboost | 1.0 | 0.105 (±0.031) |
| smotenc | random_forest | 1.0 | 0.105 (±0.020) |

Best by Recall@Precision≥0.80:

| method | model | ratio | recall_at_prec_80 |
|---|---|---|---|
| none | random_forest | 1.0 | 0.747 (±0.201) |
| class_weight_balanced | random_forest | 1.0 | 0.742 (±0.207) |
| smotenc | random_forest | 1.0 | 0.736 (±0.174) |
| tvae | random_forest | 1.0 | 0.729 (±0.198) |
| smote | random_forest | 1.0 | 0.717 (±0.229) |
| none | xgboost | 1.0 | 0.712 (±0.198) |


Figures: `pr_auc_boxplot.png`, `roc_auc_boxplot.png`, `brier_score_boxplot.png`, `balanced_accuracy_boxplot.png`, `topk_precision.png`.

## 4. SMOTE vs Synthetic Generation

Reference SMOTE mean PR-AUC = **0.831**. Per-method mean PR-AUC:

- `smote`: 0.831 (+0.000 vs SMOTE)
- `smotenc`: 0.843 (+0.012 vs SMOTE)
- `borderline_smote`: 0.828 (-0.003 vs SMOTE)
- `adasyn`: 0.830 (-0.001 vs SMOTE)
- `gaussian_copula`: 0.820 (-0.011 vs SMOTE)
- `ctgan`: 0.782 (-0.048 vs SMOTE)
- `tvae`: 0.854 (+0.023 vs SMOTE)

**Paired comparison vs SMOTE (Wilcoxon signed-rank, per fold; PR-AUC):**

| method | model | mean_diff | p_value | n |
|---|---|---|---|---|
| tvae | random_forest | 0.025 | 0.026 | 25 |
| tvae | logistic_regression | 0.023 | 0.000 | 25 |
| tvae | xgboost | 0.022 | 0.019 | 25 |
| none | logistic_regression | 0.018 | 0.003 | 25 |
| none | random_forest | 0.014 | 0.134 | 25 |
| smotenc | logistic_regression | 0.014 | 0.010 | 25 |
| smotenc | xgboost | 0.013 | 0.030 | 25 |
| class_weight_balanced | logistic_regression | 0.013 | 0.012 | 25 |
| class_weight_balanced | xgboost | 0.011 | 0.107 | 25 |
| none | xgboost | 0.011 | 0.182 | 25 |
| class_weight_balanced | random_forest | 0.011 | 0.032 | 25 |
| smotenc | random_forest | 0.009 | 0.230 | 25 |
| adasyn | logistic_regression | 0.004 | 0.442 | 25 |
| gaussian_copula | random_forest | 0.003 | 0.711 | 25 |
| borderline_smote | logistic_regression | 0.003 | 0.791 | 25 |
| gaussian_copula | xgboost | 0.000 | 0.874 | 25 |
| adasyn | random_forest | -0.003 | 0.833 | 25 |
| adasyn | xgboost | -0.004 | 0.979 | 25 |
| borderline_smote | xgboost | -0.004 | 0.578 | 25 |
| borderline_smote | random_forest | -0.008 | 0.442 | 25 |
| ctgan | random_forest | -0.031 | 0.007 | 25 |
| gaussian_copula | logistic_regression | -0.035 | 0.006 | 25 |
| ctgan | xgboost | -0.054 | 0.000 | 25 |
| ctgan | logistic_regression | -0.061 | 0.000 | 25 |

*CV folds are not fully independent; treat p-values as indicative, not confirmatory.*

- Folds where an augmentation produced no synthetic rows (skipped/failed): see `fold_metrics.csv` (n_synthetic=0 rows).

## 5. Synthetic Data Quality

**Fidelity (SDMetrics, minority synthetic vs minority real, fold 0):**

| method | overall_quality | column_shapes | column_pair_trends |
|---|---|---|---|
| gaussian_copula | 0.781 | 0.886 | 0.677 |
| ctgan | 0.718 | 0.832 | 0.604 |
| tvae | 0.736 | 0.847 | 0.625 |

**Privacy / memorization proxy (NOT a formal guarantee):**

| method | exact_duplicate_rate | categorical_quasi_duplicate_rate | dcr_mean | dcr_p05 | dcr_below_threshold_rate |
|---|---|---|---|---|---|
| gaussian_copula | 0.000 | 0.000 | 6.167 | 5.292 | 0.000 |
| ctgan | 0.000 | 0.000 | 7.032 | 5.768 | 0.000 |
| tvae | 0.000 | 0.549 | 3.842 | 3.161 | 0.392 |

Figure: `nn_distance_distribution.png` (distance-to-closest-record distribution).

## 6. Calibration Analysis

Brier score and ECE are computed on raw model probabilities in every fold (see Main Results / boxplots). Reliability curves per method are in `calibration_curves.png`. Probabilities can additionally be recalibrated with Platt scaling / isotonic regression fit inside the training fold (`cad_synth.calibration.compare_calibration`).

## 7. Interpretation

- **Outcome pattern: B** — CTGAN / TVAE が SMOTE を上回る.
  > 非線形な特徴量依存を生成モデルが捉えた可能性がある。ただし、小規模データでの記憶リスクを追加評価する必要がある。
- Top method by PR-AUC: **tvae** (0.854); SMOTE = 0.831.
- Whether synthetic generation helped: compare the per-method deltas above. Improvements of a few thousandths of PR-AUC that fall within overlapping CIs should be read as **no reliable difference** at n=303.
- Stability: with repeated CV, prefer methods whose CI excludes the SMOTE mean.

## 8. Limitations

- Small dataset (n=303): deep generative models (CTGAN/TVAE) are data-starved; treat their results cautiously and inspect duplicate / nearest-neighbour risk.
- Class-orientation: the minority is `Normal`, not `CAD`; oversampling `Normal` does not directly improve CAD detection sensitivity.
- No formal privacy guarantee; privacy metrics are proxies only.
- Public benchmark only; **no** claim of diagnostic validity, clinical usefulness or deployability is made.

## 9. Next Steps

- Run `configs/full.yaml` (5×20 CV, full method/model grid incl. LightGBM & SVM).
- Add Borderline-SMOTE/SVM-SMOTE deltas and per-ratio sweeps (0.5 / 0.75 / 1.0).
- Add TabDDPM (optional) and compare diffusion vs copula on the same folds.
- Evaluate `cad_positive` orientation as a sensitivity analysis.
