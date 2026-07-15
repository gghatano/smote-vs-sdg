# 実験レポート: Z-Alizadeh Sani データセットの不均衡分類

*設定: `report_german_credit.yaml` | CV: 5×5 = 25 folds | ラベル方向: **minority_positive** (正例 = `0`、少数クラス)。*

## 0. エグゼクティブサマリー

リーク防止の 5×5 反復層化CVのもとで、9種類のデータ拡張戦略 × 3種類の分類器を比較した。主要指標 **PR-AUC（Average Precision）** では **none が1位（0.628）** となり、SMOTE（0.588）を基準に各手法を評価した。

- 総合ランキング上位: `none`（0.628）、`class_weight_balanced`（0.626）、`smotenc`（0.614）。
- 判定パターン: **C** — SMOTE 系が最良。
- 詳細な数値・統計検定・合成品質・記憶（メモライゼーション）リスクは、以降のタブ/セクションを参照。

## 1. データセット概要

- レコード数: **1000**、生の特徴量数: **20** (ソース: `local_snapshot`)
- ターゲット `credit_risk` のクラス数: {'1': 700, '0': 300}
- 不均衡: 少数クラス = `0`。これを正例(y=1)としてモデル化。
- 特徴量型: 数値 3 / カテゴリ 17 / 削除 0（分散ゼロ: なし）。
- 欠損値: データセットはほぼ完全。中央値/最頻値補完を fold ごとに fit する。

## 2. 実験設計

- **CV**: RepeatedStratifiedKFold、5 分割 × 5 反復 (random_state=42)。
- **モデル**: logistic_regression, random_forest, xgboost。
- **サンプリング手法**: none, class_weight_balanced, smote, smotenc, borderline_smote, adasyn, gaussian_copula, ctgan, tvae。
- **サンプリング比率**: [1.0]（拡張後の 少数/多数 比）。
- **リーク防止**: 補完・エンコーディング・スケーリング・リサンプリング・合成生成は、**すべて各 training fold 内でのみ** fit する。test fold は一切使用しない。合成生成器は training fold で1回学習し、モデル間で再利用する（モデルごとに再学習しない）。

## 3. 主要な結果

主要指標: **PR-AUC（Average Precision）** — 少数クラスを正例とするタスクに適切。

**平均 PR-AUC による総合ランキング（モデル平均、ratio=1.0）:**

| rank | method | mean average_precision |
|---|---|---|
| 1 | none | 0.628 |
| 2 | class_weight_balanced | 0.626 |
| 3 | smotenc | 0.614 |
| 4 | tvae | 0.611 |
| 5 | gaussian_copula | 0.596 |
| 6 | borderline_smote | 0.591 |
| 7 | smote | 0.588 |
| 8 | adasyn | 0.587 |
| 9 | ctgan | 0.563 |

**指標別の最良 (method, model):**

PR-AUC による最良:

| method | model | ratio | average_precision |
|---|---|---|---|
| none | random_forest | 1.0 | 0.642 (±0.049) |
| class_weight_balanced | random_forest | 1.0 | 0.640 (±0.051) |
| none | xgboost | 1.0 | 0.628 (±0.059) |
| class_weight_balanced | xgboost | 1.0 | 0.627 (±0.060) |
| tvae | logistic_regression | 1.0 | 0.617 (±0.052) |
| gaussian_copula | random_forest | 1.0 | 0.616 (±0.048) |

Balanced Accuracy による最良:

| method | model | ratio | balanced_accuracy |
|---|---|---|---|
| gaussian_copula | random_forest | 1.0 | 0.717 (±0.029) |
| class_weight_balanced | logistic_regression | 1.0 | 0.713 (±0.026) |
| class_weight_balanced | random_forest | 1.0 | 0.710 (±0.029) |
| class_weight_balanced | xgboost | 1.0 | 0.704 (±0.038) |
| gaussian_copula | logistic_regression | 1.0 | 0.704 (±0.033) |
| adasyn | logistic_regression | 1.0 | 0.699 (±0.026) |

Brier スコアによる最良（小さいほど良い）:

| method | model | ratio | brier_score |
|---|---|---|---|
| none | random_forest | 1.0 | 0.165 (±0.007) |
| none | xgboost | 1.0 | 0.167 (±0.016) |
| none | logistic_regression | 1.0 | 0.168 (±0.014) |
| tvae | random_forest | 1.0 | 0.172 (±0.012) |
| smotenc | random_forest | 1.0 | 0.172 (±0.011) |
| class_weight_balanced | random_forest | 1.0 | 0.175 (±0.010) |

Recall@Precision≥0.80 による最良:

| method | model | ratio | recall_at_prec_80 |
|---|---|---|---|
| class_weight_balanced | random_forest | 1.0 | 0.239 (±0.129) |
| none | random_forest | 1.0 | 0.233 (±0.122) |
| class_weight_balanced | xgboost | 1.0 | 0.215 (±0.153) |
| none | xgboost | 1.0 | 0.211 (±0.162) |
| smotenc | xgboost | 1.0 | 0.210 (±0.153) |
| tvae | logistic_regression | 1.0 | 0.207 (±0.124) |


図: `pr_auc_boxplot.png`, `roc_auc_boxplot.png`, `brier_score_boxplot.png`, `balanced_accuracy_boxplot.png`, `topk_precision.png`。

## 4. SMOTE と合成生成の比較

基準となる SMOTE の平均 PR-AUC = **0.588**。手法別の平均 PR-AUC:

- `smote`: 0.588（SMOTE比 +0.000）
- `smotenc`: 0.614（SMOTE比 +0.025）
- `borderline_smote`: 0.591（SMOTE比 +0.002）
- `adasyn`: 0.587（SMOTE比 -0.001）
- `gaussian_copula`: 0.596（SMOTE比 +0.008）
- `ctgan`: 0.563（SMOTE比 -0.025）
- `tvae`: 0.611（SMOTE比 +0.022）

**SMOTE とのペア比較（Wilcoxon 符号順位検定、fold 単位、PR-AUC）:**

| method | model | mean_diff | p_value | n |
|---|---|---|---|---|
| tvae | logistic_regression | 0.052 | 0.000 | 25 |
| none | logistic_regression | 0.050 | 0.000 | 25 |
| smotenc | logistic_regression | 0.048 | 0.000 | 25 |
| class_weight_balanced | logistic_regression | 0.046 | 0.000 | 25 |
| none | xgboost | 0.036 | 0.000 | 25 |
| class_weight_balanced | xgboost | 0.035 | 0.002 | 25 |
| none | random_forest | 0.034 | 0.000 | 25 |
| class_weight_balanced | random_forest | 0.031 | 0.001 | 25 |
| smotenc | xgboost | 0.024 | 0.063 | 25 |
| tvae | xgboost | 0.023 | 0.090 | 25 |
| gaussian_copula | logistic_regression | 0.022 | 0.008 | 25 |
| gaussian_copula | random_forest | 0.008 | 0.252 | 25 |
| borderline_smote | logistic_regression | 0.007 | 0.173 | 25 |
| borderline_smote | xgboost | 0.006 | 0.067 | 25 |
| smotenc | random_forest | 0.004 | 0.711 | 25 |
| adasyn | logistic_regression | 0.002 | 0.791 | 25 |
| adasyn | xgboost | 0.001 | 0.596 | 25 |
| borderline_smote | random_forest | -0.006 | 0.353 | 25 |
| gaussian_copula | xgboost | -0.006 | 0.442 | 25 |
| adasyn | random_forest | -0.007 | 0.263 | 25 |
| ctgan | xgboost | -0.008 | 0.458 | 25 |
| tvae | random_forest | -0.009 | 0.381 | 25 |
| ctgan | random_forest | -0.028 | 0.012 | 25 |
| ctgan | logistic_regression | -0.039 | 0.004 | 25 |

*CV fold は完全独立ではないため、p 値は確定的ではなく示唆的なものとして扱う。*

- 合成行が生成されなかった（スキップ/失敗した）fold: `fold_metrics.csv` の n_synthetic=0 行を参照。

## 5. 合成データの品質

**忠実度(fidelity)（SDMetrics、少数クラスの合成 vs 実データ、fold 0）:**

| method | overall_quality | column_shapes | column_pair_trends |
|---|---|---|---|
| gaussian_copula | 0.878 | 0.930 | 0.826 |
| ctgan | 0.802 | 0.850 | 0.753 |
| tvae | 0.841 | 0.868 | 0.813 |

**プライバシー / 記憶（メモライゼーション）代理指標（正式な保証ではない）:**

| method | exact_duplicate_rate | categorical_quasi_duplicate_rate | dcr_mean | dcr_p05 | dcr_below_threshold_rate |
|---|---|---|---|---|---|
| gaussian_copula | 0.000 | 0.000 | 3.216 | 2.521 | 0.009 |
| ctgan | 0.000 | 0.000 | 3.415 | 2.726 | 0.006 |
| tvae | 0.000 | 0.016 | 2.458 | 1.561 | 0.338 |

図: `nn_distance_distribution.png`（最近傍実レコードまでの距離の分布）。

## 6. 確率校正（キャリブレーション）

Brier スコアと ECE は、各 fold の生の予測確率に対して計算する（主要な結果／箱ひげ図を参照）。手法別の信頼性曲線は `calibration_curves.png` にある。確率はさらに、training fold 内で fit した Platt スケーリング / isotonic 回帰によって再校正できる（`cad_synth.calibration.compare_calibration`）。

## 7. 解釈

- **判定パターン: C** — SMOTE 系が最良。
  > 小規模データでは、深層生成モデルは学習データ不足により SMOTE を安定的に上回らない可能性がある。
- PR-AUC による最良手法: **none**（0.628）; SMOTE = 0.588。
- 合成生成が寄与したか: 上記の手法別デルタを比較する。CI が重なる範囲に収まる 数千分の一程度の PR-AUC 改善は、n=303 では **信頼できる差ではない** と解釈する。
- 安定性: 反復 CV では、CI が SMOTE の平均を含まない手法を優先する。

## 8. 制約

- 小規模データ（n=303）: 深層生成モデル（CTGAN/TVAE）はデータ不足。結果は慎重に扱い、重複／最近傍リスクを点検する。
- クラス方向: 少数クラスは `CAD` ではなく `Normal`。`Normal` のオーバーサンプリングは CAD 検出感度を直接改善しない。
- 正式なプライバシー保証はない。プライバシー指標は代理に過ぎない。
- 公開ベンチマークのみ。診断的有効性・臨床的有用性・実運用可能性についての**いかなる主張も行わない**。

## 9. 今後のステップ

- `configs/full.yaml` を実行（5×20 CV、LightGBM/SVM を含む全手法・全モデルのグリッド）。
- Borderline-SMOTE/SVM-SMOTE のデルタと比率スイープ（0.5 / 0.75 / 1.0）を追加。
- TabDDPM（任意）を追加し、同一 fold で拡散モデルと copula を比較。
- 感度分析として `cad_positive` 方向も評価。
