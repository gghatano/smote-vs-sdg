# 実験レポート: Z-Alizadeh Sani データセットの不均衡分類

*設定: `report_pima.yaml` | CV: 5×5 = 25 folds | ラベル方向: **minority_positive** (正例 = `1`、少数クラス)。*

## 0. エグゼクティブサマリー

リーク防止の 5×5 反復層化CVのもとで、9種類のデータ拡張戦略 × 3種類の分類器を比較した。主要指標 **PR-AUC（Average Precision）** では **class_weight_balanced が1位（0.709）** となり、SMOTE（0.704）を基準に各手法を評価した。

- 総合ランキング上位: `class_weight_balanced`（0.709）、`none`（0.708）、`ctgan`（0.704）。
- 判定パターン: **D** — class_weight / threshold tuning が最良。
- 詳細な数値・統計検定・合成品質・記憶（メモライゼーション）リスクは、以降のタブ/セクションを参照。

## 1. データセット概要

- レコード数: **768**、生の特徴量数: **8** (ソース: `local_snapshot`)
- ターゲット `Outcome` のクラス数: {'0': 500, '1': 268}
- 不均衡: 少数クラス = `1`。これを正例(y=1)としてモデル化。
- 特徴量型: 数値 8 / カテゴリ 0 / 削除 0（分散ゼロ: なし）。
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
| 1 | class_weight_balanced | 0.709 |
| 2 | none | 0.708 |
| 3 | ctgan | 0.704 |
| 4 | smotenc | 0.704 |
| 5 | smote | 0.704 |
| 6 | tvae | 0.700 |
| 7 | adasyn | 0.694 |
| 8 | borderline_smote | 0.691 |
| 9 | gaussian_copula | 0.691 |

**指標別の最良 (method, model):**

PR-AUC による最良:

| method | model | ratio | average_precision |
|---|---|---|---|
| none | logistic_regression | 1.0 | 0.722 (±0.052) |
| class_weight_balanced | logistic_regression | 1.0 | 0.721 (±0.051) |
| smote | logistic_regression | 1.0 | 0.720 (±0.052) |
| smotenc | logistic_regression | 1.0 | 0.720 (±0.052) |
| adasyn | logistic_regression | 1.0 | 0.716 (±0.052) |
| borderline_smote | logistic_regression | 1.0 | 0.714 (±0.052) |

Balanced Accuracy による最良:

| method | model | ratio | balanced_accuracy |
|---|---|---|---|
| tvae | random_forest | 1.0 | 0.752 (±0.034) |
| class_weight_balanced | random_forest | 1.0 | 0.749 (±0.032) |
| smote | random_forest | 1.0 | 0.747 (±0.030) |
| smotenc | random_forest | 1.0 | 0.747 (±0.030) |
| smote | logistic_regression | 1.0 | 0.747 (±0.038) |
| smotenc | logistic_regression | 1.0 | 0.747 (±0.038) |

Brier スコアによる最良（小さいほど良い）:

| method | model | ratio | brier_score |
|---|---|---|---|
| none | logistic_regression | 1.0 | 0.158 (±0.015) |
| none | random_forest | 1.0 | 0.159 (±0.013) |
| class_weight_balanced | random_forest | 1.0 | 0.163 (±0.016) |
| smote | random_forest | 1.0 | 0.163 (±0.016) |
| smotenc | random_forest | 1.0 | 0.163 (±0.016) |
| ctgan | random_forest | 1.0 | 0.166 (±0.016) |

Recall@Precision≥0.80 による最良:

| method | model | ratio | recall_at_prec_80 |
|---|---|---|---|
| class_weight_balanced | logistic_regression | 1.0 | 0.406 (±0.152) |
| none | logistic_regression | 1.0 | 0.404 (±0.161) |
| smote | logistic_regression | 1.0 | 0.401 (±0.165) |
| smotenc | logistic_regression | 1.0 | 0.401 (±0.165) |
| adasyn | logistic_regression | 1.0 | 0.391 (±0.163) |
| borderline_smote | logistic_regression | 1.0 | 0.389 (±0.154) |


図: `pr_auc_boxplot.png`, `roc_auc_boxplot.png`, `brier_score_boxplot.png`, `balanced_accuracy_boxplot.png`, `topk_precision.png`。

## 4. SMOTE と合成生成の比較

基準となる SMOTE の平均 PR-AUC = **0.704**。手法別の平均 PR-AUC:

- `smote`: 0.704（SMOTE比 +0.000）
- `smotenc`: 0.704（SMOTE比 +0.000）
- `borderline_smote`: 0.691（SMOTE比 -0.013）
- `adasyn`: 0.694（SMOTE比 -0.009）
- `gaussian_copula`: 0.691（SMOTE比 -0.013）
- `ctgan`: 0.704（SMOTE比 +0.001）
- `tvae`: 0.700（SMOTE比 -0.003）

**SMOTE とのペア比較（Wilcoxon 符号順位検定、fold 単位、PR-AUC）:**

| method | model | mean_diff | p_value | n |
|---|---|---|---|---|
| ctgan | random_forest | 0.014 | 0.052 | 25 |
| class_weight_balanced | random_forest | 0.010 | 0.001 | 25 |
| none | random_forest | 0.010 | 0.022 | 25 |
| class_weight_balanced | xgboost | 0.003 | 0.411 | 25 |
| none | logistic_regression | 0.002 | 0.127 | 25 |
| class_weight_balanced | logistic_regression | 0.001 | 0.156 | 25 |
| none | xgboost | 0.001 | 0.508 | 25 |
| tvae | xgboost | 0.000 | 0.916 | 25 |
| ctgan | xgboost | 0.000 | 0.731 | 25 |
| smotenc | logistic_regression | 0.000 | 1.000 | 25 |
| smotenc | xgboost | 0.000 | 1.000 | 25 |
| smotenc | random_forest | 0.000 | 1.000 | 25 |
| gaussian_copula | random_forest | -0.002 | 0.874 | 25 |
| tvae | random_forest | -0.003 | 0.672 | 25 |
| adasyn | logistic_regression | -0.004 | 0.007 | 25 |
| gaussian_copula | xgboost | -0.006 | 0.542 | 25 |
| borderline_smote | logistic_regression | -0.006 | 0.042 | 25 |
| tvae | logistic_regression | -0.007 | 0.220 | 25 |
| adasyn | xgboost | -0.011 | 0.022 | 25 |
| ctgan | logistic_regression | -0.011 | 0.141 | 25 |
| borderline_smote | xgboost | -0.013 | 0.015 | 25 |
| adasyn | random_forest | -0.013 | 0.008 | 25 |
| borderline_smote | random_forest | -0.020 | 0.003 | 25 |
| gaussian_copula | logistic_regression | -0.031 | 0.001 | 25 |

*CV fold は完全独立ではないため、p 値は確定的ではなく示唆的なものとして扱う。*

- 合成行が生成されなかった（スキップ/失敗した）fold: `fold_metrics.csv` の n_synthetic=0 行を参照。

## 5. 合成データの品質

**忠実度(fidelity)（SDMetrics、少数クラスの合成 vs 実データ、fold 0）:**

| method | overall_quality | column_shapes | column_pair_trends |
|---|---|---|---|
| gaussian_copula | 0.826 | 0.744 | 0.909 |
| ctgan | 0.681 | 0.661 | 0.700 |
| tvae | 0.882 | 0.802 | 0.961 |

**プライバシー / 記憶（メモライゼーション）代理指標（正式な保証ではない）:**

| method | exact_duplicate_rate | dcr_mean | dcr_p05 | dcr_below_threshold_rate |
|---|---|---|---|---|
| gaussian_copula | 0.000 | 1.853 | 0.978 | 0.011 |
| ctgan | 0.000 | 2.020 | 1.180 | 0.005 |
| tvae | 0.000 | 1.175 | 0.715 | 0.048 |

図: `nn_distance_distribution.png`（最近傍実レコードまでの距離の分布）。

## 6. 確率校正（キャリブレーション）

Brier スコアと ECE は、各 fold の生の予測確率に対して計算する（主要な結果／箱ひげ図を参照）。手法別の信頼性曲線は `calibration_curves.png` にある。確率はさらに、training fold 内で fit した Platt スケーリング / isotonic 回帰によって再校正できる（`cad_synth.calibration.compare_calibration`）。

## 7. 解釈

- **判定パターン: D** — class_weight / threshold tuning が最良。
  > このデータでは、データ拡張よりも分類器側の不均衡対応で十分な可能性がある。
- PR-AUC による最良手法: **class_weight_balanced**（0.709）; SMOTE = 0.704。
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
