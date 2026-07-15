# cad-imbalance-synth — Z-Alizadeh Sani データセットにおける SMOTE と合成データ生成の比較

**SMOTE 系オーバーサンプリング**と**表形式データの合成生成**（Gaussian Copula / CTGAN / TVAE）を、
**リーク防止を徹底した交差検証**のもとで比較する実験プロジェクトです。対象は
**Z-Alizadeh Sani 冠動脈疾患データセット**（患者303名）。

> ⚠️ 本リポジトリは**公開データセットを用いた機械学習手法の比較ベンチマーク**です。
> 診断的有効性・臨床的有用性・実運用可能性・患者レベルのプライバシー保護について、
> いかなる主張も行いません（後述「制約」参照）。

📊 **公開レポート（GitHub Pages）**: https://gghatano.github.io/smote-vs-sdg/

---

## 1. プロジェクト概要

データセットは303レコード・約54特徴量で、クラス構成は **CAD = 216 / Normal = 87**。
したがって**少数クラスは `CAD` ではなく `Normal`** です。本実験では少数クラス補正として自然な
`Normal` を正例（`label_orientation: normal_positive`）とし、課題を「疾患検出の感度改善」ではなく
**不均衡表形式データのリサンプリング比較**として設計しています。

同一の reps 付き層化交差検証のもとで、以下を比較します。

- **無拡張**: `none`, `class_weight_balanced`
- **SMOTE 系**: `smote`, `smotenc`, `borderline_smote`, `adasyn`
  （`full` では `random_oversampling`, `svm_smote`, `smote_tomek`, `smote_enn` も）
- **合成生成（SDV）**: `gaussian_copula`, `ctgan`, `tvae`

分類器は `logistic_regression`, `random_forest`, `xgboost`（`full` では `lightgbm`, `svm_rbf` も）。
分類性能・確率校正・合成データの忠実度（fidelity）・記憶／プライバシー代理指標を測定します。

中心的な問い（仮説 H1〜H3）: わずか303件で、深層生成モデル（CTGAN/TVAE）は軽量な統計的生成
（Gaussian Copula）や古典的 SMOTE を上回るのか、それとも小規模データの不安定さが支配するのか。

## 2. 主要な結果（要約）

`configs/report.yaml`（5×5 CV・9手法 incl. CTGAN/TVAE・3モデル＝675 fold 評価）の結果。
主要指標は **PR-AUC（Average Precision）**（少数クラスが正例のため）。

| 順位 | 手法 | PR-AUC（平均） | 所見 |
|---|---|---|---|
| 1 | **tvae** | **0.854** | SMOTE を全モデルで有意に上回るが、**記憶バイアス**が強い（下記）|
| 2 | none | 0.845 | 無拡張が2位。拡張の利得は限定的（ROC-AUC≈0.93で元々分離良好）|
| 3 | smotenc | 0.843 | SMOTE 系で最良・最も安全な改善シグナル |
| 4 | class_weight_balanced | 0.842 | 分類器側の不均衡対応も同等 |
| 5 | smote | 0.831 | 基準 |
| 6 | adasyn | 0.830 | |
| 7 | borderline_smote | 0.828 | |
| 8 | **gaussian_copula** | 0.820 | **SMOTE 未満（H2 不成立）**。ただし重複ゼロ・最高 DCR で最も安全 |
| 9 | **ctgan** | 0.782 | 全モデルで最下位（n=303 でデータ不足）|

**重要な但し書き（TVAE の記憶バイアス）**: TVAE は PR-AUC で最良ですが、合成行の
**距離-to-最近傍実レコード（DCR）平均が最小（3.84 / GC 6.17 / CTGAN 7.03）**、
**39% が閾値内**、**カテゴリ準重複率 55%** であり、実データを強く「記憶」しています。
その利得は近似コピーで水増しされている可能性が高く、安全な勝者とは言えません。

**結論（Pattern B → C のニュアンス）**: SMOTE を統計的に上回る唯一の手法（TVAE）は記憶に依存し、
安全な生成モデル（Gaussian Copula・CTGAN）は SMOTE を上回りません。**n=303 では、合成生成が
SMOTE や無拡張に対して明確かつ安全な優位をもたらすとは言えず**、utility と fidelity/privacy の
トレードオフ（H4）が支配的です。実務的には `smotenc` または `class_weight` が安全な選択です。

## 3. データの取得

主データソースは UCI ML Repository の id **412**（Z-Alizadeh Sani）。ローダ
（`src/cad_synth/data.py`）は次の順で試行します。

1. `data/raw/` 内の**ローカルスナップショット**（`z_alizadeh_sani.xlsx`/`.csv`）
2. ネットワークが利用可能なら `ucimlrepo.fetch_ucirepo(id=412)`

> 注: 一部の実行環境ではネットワークポリシーにより `archive.ics.uci.edu` が遮断されます。
> そのため本リポジトリは、レコード数（303）・クラス構成（Cad 216 / Normal 87）が UCI と一致する
> 公開ミラー由来のローカルスナップショットを同梱しています。UCI から再取得する場合は
> `python -c "from ucimlrepo import fetch_ucirepo; fetch_ucirepo(id=412)"`。

## 4. セットアップ

**[uv](https://docs.astral.sh/uv/)** によりバージョン完全固定（`pyproject.toml` + `uv.lock`）で
再現可能な環境を構築します。

```bash
uv sync --extra dev          # 固定された lockfile から .venv を作成
uv run python -c "import cad_synth; print(cad_synth.__version__)"
```

pip フォールバック（同じく固定版）:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 5. 高速実験の実行（スモークテスト）

```bash
uv run python experiments/run_single.py --task profile       # データプロファイル
uv run python experiments/run_experiment.py --config configs/fast.yaml
```

`fast.yaml`（3×2 CV・4手法・2モデル）は1分未満で完了し、最小受け入れ基準を満たします。

## 6. 本実験の実行

```bash
# 公開レポート用の包括的設定（5x5 CV・9手法・3モデル, CTGAN/TVAE 含む）— 約20分:
uv run python experiments/run_experiment.py --config configs/report.yaml

# より重い標準/フル設定:
uv run python experiments/run_experiment.py --config configs/default.yaml  # 5x10・3比率
uv run python experiments/run_experiment.py --config configs/full.yaml     # 5x20・全手法/全モデル

# 集計:
uv run python experiments/summarize_results.py --input outputs/metrics/fold_metrics.csv
```

出力は `outputs/` に保存されます。

```
outputs/
  metrics/   fold_metrics.csv, aggregate_metrics.csv, method_model_summary.csv,
             statistical_tests.csv, synthetic_quality.csv, fold_predictions.csv
  figures/   pr_auc_boxplot.png, roc_auc_boxplot.png, brier_score_boxplot.png, ...
  synthetic_samples/  fold_0_<method>_r1.0.csv
  reports/   experiment_report.md, method_glossary.md, engineering_notes.md, data_profile.md, experiment_report.html
```

### HTML レポートの生成

```bash
uv run python experiments/build_report_html.py
# -> outputs/reports/experiment_report.html  （図を埋め込んだスタンドアロンHTML）
```

レポートは**タブ構成の日本語HTML**として生成されます（概要 / 実験設計 / 主要な結果 /
SMOTE vs 合成生成 / 手法の解説 / 解釈・制約 / エンジニアリング・前処理 / 図）。ビルダーは
`experiment_report.md`・`method_glossary.md`（各手法の解説と参考URL）・
`engineering_notes.md`（前処理パイプライン等の実装詳細）・`data_profile.md` を読み込み、
各図を base64 で埋め込んだ単一ファイルを出力します。
JavaScript 無効時も全タブが縦積みで表示され、内容はすべて読めます。

## 7. 複数データセットでの比較（別データでの追試）

同一の実験設計を、性質の異なる不均衡二値分類データセットに適用して比較できます。
対応データセット（`data.py` の `DATASETS` レジストリ）:

| name | データセット | n | 型 | 少数クラス |
|---|---|---|---|---|
| `z_alizadeh_sani` | Z-Alizadeh Sani 冠動脈疾患 | 303 | 数値+カテゴリ | Normal (28.7%) |
| `pima` | Pima Indians 糖尿病 | 768 | 全数値 | 1 (34.9%) |
| `german_credit` | German Credit 信用リスク | 1000 | 数値+カテゴリ（混在） | bad (30.0%) |
| `heart_disease` | Heart Disease (Cleveland) | 303 | 数値コード | 0 (45.5%) |

```bash
# 追加データセットのスナップショットを data/raw/ に取得（オフライン再現用）
uv run python scripts/fetch_datasets.py

# 各データセットで report 相当の実験を実行（出力は outputs/<dataset>/ 配下）
uv run python experiments/run_experiment.py --config configs/report_pima.yaml
uv run python experiments/run_experiment.py --config configs/report_german_credit.yaml
uv run python experiments/run_experiment.py --config configs/report_heart_disease.yaml

# 全データセットを横断する統合比較レポートを生成
uv run python experiments/build_comparison_html.py
# -> outputs/reports/comparison_report.html
```

統合比較レポートは、データセット一覧・手法別 PR-AUC の横断比較表・横断バーチャート・
データセット別の詳細タブ（ランキング / SMOTE比 / 合成品質 / 図）・手法の解説・
エンジニアリングノートをタブ構成でまとめます。公開ページ
（`docs/index.html`）はこの比較レポート、`docs/z_alizadeh_sani.html` は
Z-Alizadeh Sani の詳細レポートです。

### GitHub Pages での公開（Actions デプロイ）

Pages の Source を **「GitHub Actions」** に設定すると、`main` への push 時に
`.github/workflows/deploy-pages.yml` が `docs/` を自動デプロイします。
公開URL: **https://gghatano.github.io/smote-vs-sdg/**

レポートを更新したら、スナップショットを差し替えてコミット/プッシュすれば Pages も更新されます。

```bash
cp outputs/reports/experiment_report.html docs/index.html
git add docs/index.html && git commit -m "Update published report" && git push
```

## 8. 結果の解釈方法

主要指標は **PR-AUC（Average Precision）**（正例が少数クラスのとき適切）。レポートは結果を
次の4パターンに分類します（SPEC §24）。

| パターン | 意味 |
|---|---|
| **A** | Gaussian Copula > SMOTE → 小規模データでは軽量な統計的生成が有利 |
| **B** | CTGAN / TVAE > SMOTE → 生成モデルが非線形依存を捕捉（記憶リスク要確認）|
| **C** | SMOTE が最良 → n=303 では深層生成モデルがデータ不足 |
| **D** | class_weight / threshold tuning が最良 → 分類器側の不均衡対応で十分 |

改善は信頼区間と併せて読んでください。数千分の一の PR-AUC 差が重なる CI 内に収まる場合、
n=303 では**有意な差ではない**と解釈します。`statistical_tests.csv` は各手法と SMOTE の
fold 単位ペア比較（Wilcoxon）です。CV fold は完全独立ではないため、p 値は示唆的に扱います。

合成品質セクションでは **fidelity（本物らしさ）** と **utility（分類への寄与）** を分けて評価し
（両者は乖離しうる, H4）、小規模データでは深層生成モデルが行をコピーしうるため
**記憶代理指標**（完全重複率・最近傍距離 DCR）も報告します。

## 9. 制約

- **小規模データ（n=303）**: CTGAN/TVAE はデータ不足。結果は慎重に扱い、重複/最近傍を点検。
- **クラス方向**: 少数クラスは `Normal` のため、オーバーサンプリングは CAD 検出感度を直接改善しない。
  感度分析として `cad_positive` 方向も利用可能。
- **プライバシー保証なし**: 指標は代理であり差分プライバシー保証ではない。実際の
  membership inference attack も行わない。
- **臨床的主張なし**: 公開ベンチマーク上の比較のみ。

## リーク防止（設計上の保証）

欠損補完・エンコーディング・スケーリング・リサンプリング・合成生成・閾値調整・確率校正は、
すべて**各 training fold 内でのみ** fit します。test fold は拡張・前処理の学習に一切使われません。
synthesizer は fold ごとに1回学習し、モデル間で再利用します（モデルごとに再学習しません）。
詳細は SPEC §19。

## リポジトリ構成

```
configs/         fast.yaml, default.yaml, report.yaml, full.yaml,
                 report_pima.yaml, report_german_credit.yaml, report_heart_disease.yaml
scripts/         fetch_datasets.py（追加データセットの取得）
src/cad_synth/   data, preprocessing, split, models, samplers, synthesizers,
                 evaluation, calibration, privacy, reporting, utils
experiments/     run_experiment.py, run_single.py, summarize_results.py,
                 build_report_html.py, build_comparison_html.py
tests/           test_data, test_preprocessing, test_samplers, test_evaluation
data/raw/        z_alizadeh_sani.xlsx, pima_indians_diabetes.csv,
                 german_credit.csv, heart_disease_cleveland.csv
docs/            index.html（統合比較レポート）, z_alizadeh_sani.html（詳細レポート）
outputs/         metrics, figures, synthetic_samples, reports,
                 pima/, german_credit/, heart_disease/（データセット別出力）
.github/workflows/deploy-pages.yml   GitHub Pages 自動デプロイ
```

完全な仕様は `SPEC.md` を参照してください。
