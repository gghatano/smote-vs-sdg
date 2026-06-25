# SPEC: Z-Alizadeh Sani Dataset に対する SMOTE・合成データ生成比較実験

## 1. 目的

Z-Alizadeh Sani coronary artery disease dataset を用いて、既存の SMOTE 系オーバーサンプリング手法と、Gaussian Copula / CTGAN / TVAE / TabDDPM 等の合成データ生成手法を比較する。

主目的は以下。

1. SMOTE による少数クラス補正を再現する。
2. SMOTE の代替として表形式合成データ生成を適用する。
3. 分類性能、安定性、確率校正、合成データ品質を比較する。
4. 小規模医療系表形式データにおいて、生成モデルが SMOTE より有効な条件、または有効でない条件を明らかにする。

## 2. 背景

Z-Alizadeh Sani dataset は、303件の患者データと54特徴量を含む冠動脈疾患分類データである。UCIでは、特徴量が demographic、symptom and examination、ECG、laboratory and echo の4群に分かれると説明されている。

既存研究では、同データセットについて CAD 216件、Normal 87件というクラス構成が報告されている。このため、単純な二値分類では Normal 側が少数クラスになる。

本実験では、SMOTE を基準手法とし、以下の合成データ生成手法を比較する。

- Gaussian Copula
- CTGAN
- TVAE
- optional: CopulaGAN
- optional: TabDDPM
- optional: TabSyn / diffusion 系手法

SDV は単一テーブル向けに GaussianCopulaSynthesizer、CTGANSynthesizer、TVAESynthesizer などを提供している。Gaussian Copula は古典的統計モデルとして高速・透明性が高く、CTGAN / TVAE はより高い fidelity を狙うニューラルネットワーク系の手法と位置づけられる。TabDDPM は、連続値・離散値を含む表形式データに diffusion model を適用する手法である。

## 3. 実験仮説

- **H1**: SMOTE は小規模データでは安定する可能性が高い。Z-Alizadeh Sani は303件と小規模であり、深層生成モデルは学習データを十分に得られない可能性があるため、SMOTE / Borderline-SMOTE / class_weight の方が安定する可能性がある。
- **H2**: Gaussian Copula は小規模データに対して有力な比較対象である。ニューラル生成モデルより軽量であり、小規模データでも過学習リスクが相対的に低い可能性がある。
- **H3**: CTGAN / TVAE は性能改善する可能性があるが、過学習・記憶リスクを評価すべきである。303件規模では既存データを記憶する可能性があるため、分類性能だけでなく最近傍距離・重複率・membership proxy を評価する。
- **H4**: 分類性能と合成データ品質は一致しない可能性がある。utility と fidelity を分けて評価する。
- **H5**: 「CAD 検出」を主目的にする場合、少数クラス補正の設計を再検討する必要がある。label orientation A (CAD=1) と B (Normal=1) の2通りを評価し、主要比較は少数クラス補正として自然な B を基準とする。

## 4. スコープ

**In scope**: UCI Z-Alizadeh Sani dataset の取得、前処理、ベースライン分類器、SMOTE 系手法、合成データ生成手法、repeated stratified cross-validation、結果集計、図表出力、実験レポート生成。

**Out of scope**: 臨床的有効性の主張、実医療データへの一般化、差分プライバシー保証、本格的な membership inference attack、医療機器・診断支援システムとしての評価。

## 5. 使用データ

- Primary: Z-Alizadeh Sani (UCI ID 412, 303 records, 54 features, target CAD/Normal)
- Optional: Extension of Z-Alizadeh Sani (UCI ID 411, 303 records, 59 features)

拡張版は optional。まずは ID 412 のオリジナルで実験する。

> 実装メモ: 組織の egress ポリシーにより `archive.ics.uci.edu` への直接アクセスが遮断されていたため、本リポジトリでは UCI と同一内容の公開ミラー (GitHub: Maan2911/Z-Alizadeh-sani-data-set, `Z-Alizadeh sani dataset.xlsx`) を `data/raw/` に取得して使用する。レコード数303・クラス構成 (Cad 216 / Normal 87) は UCI の記載と一致することを確認済み。

## 6-25. 実装方針・手法・評価

詳細はリポジトリの `README.md` および `configs/*.yaml`、`src/cad_synth/` 実装を参照。要点:

- **リーク防止 (最重要)**: すべての imputation / encoding / scaling / resampling / synthetic generation / threshold tuning / calibration は **各 training fold 内でのみ** fit する。CV split 前に全データへ適用してはならない。
- **CV**: RepeatedStratifiedKFold (default 5x10, fast 3x2)。
- **比較手法**: no-aug (none, class_weight_balanced, threshold_tuning), SMOTE系 (smote, smotenc, borderline_smote, adasyn, ...), 合成 (gaussian_copula, ctgan, tvae)。
- **分類器**: logistic_regression, random_forest, xgboost (+ optional lightgbm, svm_rbf)。
- **分類metrics**: roc_auc, average_precision(PR-AUC), f1, macro_f1, balanced_accuracy, recall, precision, specificity, sensitivity, mcc, confusion matrix, recall@fixed-precision, precision@top-k。
- **校正**: brier, ECE, calibration curve, Platt / isotonic。
- **合成品質**: SDMetrics fidelity, TRTR/TSTR/TR+STR utility, privacy proxy (duplicate rate, nearest-neighbor distance, DCR分布)。
- **拡張プロトコル**: minority class を fold 内で同定し、synthesizer を training data のみで学習、目標比率 (0.5/0.75/1.0) まで生成、元データに付加して分類器を学習、未使用 test fold で評価。
- **統計比較**: SMOTE を baseline とした fold 単位の paired 比較 (mean_diff, Wilcoxon p-value)。CV fold は完全独立ではないため過度な有意性主張はしない。

## 26. 実装方針 (Claude Code 向け)

correctness と leakage prevention を手法数より優先する。実装順:
1. data loading + profiling
2. preprocessing + CV split
3. no-aug / SMOTE系 baselines
4. Gaussian Copula augmentation
5. CTGAN / TVAE augmentation
6. model training + evaluation
7. reporting
8. tests

`configs/fast.yaml` を end-to-end で通してから `configs/default.yaml` を実装する。TabDDPM は optional とし、コア実験をブロックしない。
