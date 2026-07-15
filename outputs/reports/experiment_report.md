# 実験レポート: Z-Alizadeh Sani データセットの不均衡分類

*設定: `report.yaml` | CV: 5×5 = 25 folds | ラベル方向: **normal_positive**（正例 = `Normal`、少数クラス）。*

## 0. エグゼクティブサマリー

**要点:** リーク防止の5×5反復層化CV（675 fold評価）のもとで、9種類のデータ拡張戦略 × 3種類の分類器を比較した結果、**PR-AUCでは TVAE が1位（0.854）となり、SMOTE（0.831）および強力な無拡張ベースライン（0.845）を上回った**。ただし、**TVAE の優位は記憶（メモライゼーション）によって交絡しており**、慎重に解釈すべきである。

主な知見（すべての数値は `outputs/metrics/` に基づく）:

1. **TVAE は有用性(utility)で勝るが、その一部は実レコードのコピーによるもの。** TVAE は3モデルすべてで PR-AUC において SMOTE を上回る（ペアWilcoxon p = 1.6e-4 LR、0.026 RF、0.019 XGB）。しかし、その合成少数クラス行は*最も*プライバシー性が低い。最近傍実レコードまでの距離の平均 = **3.84**（Gaussian Copula の 6.17、CTGAN の 7.03 と比較）、**TVAE 行の39%が DCR 閾値を下回り**、**55%が実患者のカテゴリ準重複**である。したがって、見かけの利得は学習データの準重複によって水増しされている。これはまさに H3 で仮説とした小規模データにおける記憶リスクである。
2. **データ拡張は無拡張をかろうじて上回るのみ。** `none` は2位（0.845）。データはすでにかなり分離可能であり（ROC-AUC ≈ 0.93）、`Normal` 少数クラスのリサンプリングはほとんど寄与しない。n=303 では、適切に正則化されたベースラインを*信頼性高く安全に*上回ることは難しい。
3. **Gaussian Copula は SMOTE を上回らなかった**（0.820 < 0.831）。これは事前の期待（H2）と矛盾する。Gaussian Copula は*最も正直な*生成器であり（完全重複0/準重複0、DCR 最高値 6.17）、**balanced accuracy** では競争力がある（最良の単一セル: GC + random_forest = 0.851）。しかし PR-AUC の有用性は低く、ペア検定では RF/XGB に対して SMOTE との有意差はなく、ロジスティック回帰では*劣位*であった。
4. **CTGAN は明確に最下位**（0.782）であり、すべてのモデルで SMOTE を有意に下回る。これは n=303 でデータ不足に陥った深層GANの典型例である。
5. **SMOTE系の手法はベースライン付近に集まる**。`smotenc`（混合型に対応）はその中で最良（0.843）であり、最も安全な「実質的な」改善シグナルである。

**結論（ニュアンスを含むパターンB → C）:** SMOTE を統計的に上回る唯一の手法（TVAE）は、その一部を記憶によって達成しており、一方で*安全な*生成器（Gaussian Copula、CTGAN）は SMOTE を**上回らない**。このデータセットに対する妥当な結論は、**n=303 では合成生成が SMOTE や無拡張に対してクリーンかつ安全な優位をもたらさない**ということであり、有用性(utility)/忠実度(fidelity)/プライバシーのトレードオフ（H4）が支配的である。単純で安全なベースラインとしては `smotenc` または `class_weight` を用いるべきであり、TVAE のヘッドライン数値は臨床的シグナルではなく記憶に交絡したものとして扱うべきである。

> 日本語要約: 9手法×3分類器・リーク防止5×5 CV（計675評価）で **PR-AUC 最良は TVAE (0.854)**。
> ただし TVAE は合成行の **DCR が最小(3.84)・39%が閾値内・カテゴリ準重複55%** と実データを強く
> 「記憶」しており、利得は記憶バイアスで水増しされている可能性が高い。**Gaussian Copula(0.820) は
> SMOTE(0.831) を上回らず**（H2は不成立）、安全だが utility は劣る。**CTGAN(0.782) は全モデルで
> 最下位**。無拡張(0.845)も強く、n=303 では合成生成が SMOTE / 無拡張に対して明確かつ安全な優位を
> もたらすとは言えない（utility と fidelity/privacy のトレードオフが支配的）。実務的には smotenc /
> class_weight が安全な選択。

## 1. データセット概要

- レコード数: **303**、生の特徴量: **55**（ソース: `local_snapshot`）
- ターゲット `Cath` のクラス数: {'Cad': 216, 'Normal': 87}
- 不均衡: 少数クラス = `Normal`。正例（y=1）としてモデル化。
- 特徴量の型: 数値20、カテゴリ34、1つ削除（分散ゼロ: Exertional CP）。
- 欠損値: データセットはほぼ完全。中央値/最頻値による補完を fold ごとにフィット。

## 2. 実験設計

- **CV**: RepeatedStratifiedKFold、5分割 × 5反復（random_state=42）。
- **モデル**: logistic_regression、random_forest、xgboost。
- **サンプリング手法**: none、class_weight_balanced、smote、smotenc、borderline_smote、adasyn、gaussian_copula、ctgan、tvae。
- **サンプリング比率**: [1.0]（データ拡張後の少数クラス/多数クラス）。
- **リーク防止**: 補完、エンコーディング、スケーリング、リサンプリング、合成生成はすべて**各学習fold内でのみ**フィットし、テストfoldには一切触れない。合成器は学習foldでフィットし、モデル間で再利用する（モデルごとに再フィットしない）。

## 3. 主要な結果

主要指標: **PR-AUC（Average Precision）** — 少数クラスを正例とするタスクに適切。

**平均 PR-AUC による総合ランキング（モデル平均、ratio=1.0）:**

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

**指標別の最良（method, model）:**

PR-AUC による最良:

| method | model | ratio | average_precision |
|---|---|---|---|
| tvae | random_forest | 1.0 | 0.863 (±0.070) |
| tvae | logistic_regression | 1.0 | 0.860 (±0.068) |
| none | logistic_regression | 1.0 | 0.855 (±0.068) |
| none | random_forest | 1.0 | 0.852 (±0.075) |
| smotenc | logistic_regression | 1.0 | 0.851 (±0.072) |
| class_weight_balanced | logistic_regression | 1.0 | 0.850 (±0.073) |

Balanced Accuracy による最良:

| method | model | ratio | balanced_accuracy |
|---|---|---|---|
| gaussian_copula | random_forest | 1.0 | 0.851 (±0.050) |
| class_weight_balanced | random_forest | 1.0 | 0.851 (±0.061) |
| adasyn | random_forest | 1.0 | 0.849 (±0.053) |
| class_weight_balanced | logistic_regression | 1.0 | 0.844 (±0.048) |
| smotenc | logistic_regression | 1.0 | 0.843 (±0.048) |
| smote | random_forest | 1.0 | 0.841 (±0.048) |

Brier スコアによる最良（低いほど良い）:

| method | model | ratio | brier_score |
|---|---|---|---|
| tvae | logistic_regression | 1.0 | 0.098 (±0.030) |
| none | logistic_regression | 1.0 | 0.099 (±0.029) |
| smotenc | logistic_regression | 1.0 | 0.102 (±0.031) |
| tvae | random_forest | 1.0 | 0.103 (±0.019) |
| tvae | xgboost | 1.0 | 0.105 (±0.031) |
| smotenc | random_forest | 1.0 | 0.105 (±0.020) |

Recall@Precision≥0.80 による最良:

| method | model | ratio | recall_at_prec_80 |
|---|---|---|---|
| none | random_forest | 1.0 | 0.747 (±0.201) |
| class_weight_balanced | random_forest | 1.0 | 0.742 (±0.207) |
| smotenc | random_forest | 1.0 | 0.736 (±0.174) |
| tvae | random_forest | 1.0 | 0.729 (±0.198) |
| smote | random_forest | 1.0 | 0.717 (±0.229) |
| none | xgboost | 1.0 | 0.712 (±0.198) |


図: `pr_auc_boxplot.png`、`roc_auc_boxplot.png`、`brier_score_boxplot.png`、`balanced_accuracy_boxplot.png`、`topk_precision.png`。

## 4. SMOTE と合成生成の比較

参照となる SMOTE の平均 PR-AUC = **0.831**。手法別の平均 PR-AUC:

- `smote`: 0.831（SMOTE比 +0.000）
- `smotenc`: 0.843（SMOTE比 +0.012）
- `borderline_smote`: 0.828（SMOTE比 -0.003）
- `adasyn`: 0.830（SMOTE比 -0.001）
- `gaussian_copula`: 0.820（SMOTE比 -0.011）
- `ctgan`: 0.782（SMOTE比 -0.048）
- `tvae`: 0.854（SMOTE比 +0.023）

**SMOTE とのペア比較（Wilcoxon 符号順位検定、fold単位、PR-AUC）:**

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

*CV の fold は完全には独立ではない。p値は確証的なものではなく、あくまで参考として扱うこと。*

- データ拡張が合成行を生成しなかった fold（スキップ/失敗）: `fold_metrics.csv`（n_synthetic=0 の行）を参照。

## 5. 合成データの品質

**忠実度(fidelity)（SDMetrics、少数クラス合成 vs 少数クラス実データ、fold 0）:**

| method | overall_quality | column_shapes | column_pair_trends |
|---|---|---|---|
| gaussian_copula | 0.781 | 0.886 | 0.677 |
| ctgan | 0.718 | 0.832 | 0.604 |
| tvae | 0.736 | 0.847 | 0.625 |

**プライバシー / 記憶（メモライゼーション）の代理指標（正式な保証ではない）:**

| method | exact_duplicate_rate | categorical_quasi_duplicate_rate | dcr_mean | dcr_p05 | dcr_below_threshold_rate |
|---|---|---|---|---|---|
| gaussian_copula | 0.000 | 0.000 | 6.167 | 5.292 | 0.000 |
| ctgan | 0.000 | 0.000 | 7.032 | 5.768 | 0.000 |
| tvae | 0.000 | 0.549 | 3.842 | 3.161 | 0.392 |

図: `nn_distance_distribution.png`（最近傍実レコードまでの距離の分布）。

## 6. 確率校正（キャリブレーション）

Brier スコアと ECE は各 fold の生のモデル確率に対して計算される（主要な結果 / boxplot を参照）。手法別の信頼性曲線は `calibration_curves.png` にある。確率はさらに、学習fold内でフィットした Platt スケーリング / 等調回帰（isotonic regression）で再校正できる（`cad_synth.calibration.compare_calibration`）。

## 7. 解釈

- **結果パターン: B** — CTGAN / TVAE が SMOTE を上回る。
  > 非線形な特徴量依存を生成モデルが捉えた可能性がある。ただし、小規模データでの記憶リスクを追加評価する必要がある。
- PR-AUC による最良手法: **tvae**（0.854）。SMOTE = 0.831。
- 合成生成が有効だったかどうか: 上記の手法別デルタを比較する。信頼区間が重なる範囲に収まる数千分の一 PR-AUC 程度の改善は、n=303 では**信頼できる差ではない**と読むべきである。
- 安定性: 反復 CV では、信頼区間が SMOTE の平均を含まない手法を優先する。

## 8. 制約

- 小規模データセット（n=303）: 深層生成モデル（CTGAN/TVAE）はデータ不足に陥る。結果は慎重に扱い、重複 / 最近傍リスクを点検すべきである。
- クラス方向: 少数クラスは `CAD` ではなく `Normal` である。`Normal` のオーバーサンプリングは CAD 検出の感度を直接改善するものではない。
- 正式なプライバシー保証はない。プライバシー指標はあくまで代理指標である。
- 公開ベンチマークのみを対象としており、診断的妥当性・臨床的有用性・実運用可能性に関するいかなる主張も**行わない**。

## 9. 今後のステップ

- `configs/full.yaml` を実行する（5×20 CV、LightGBM・SVM を含む全手法/全モデルのグリッド）。
- Borderline-SMOTE/SVM-SMOTE のデルタと比率別スイープ（0.5 / 0.75 / 1.0）を追加する。
- TabDDPM（任意）を追加し、同一 fold 上で拡散モデルと copula を比較する。
- 感度分析として `cad_positive` 方向を評価する。
