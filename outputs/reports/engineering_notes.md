# エンジニアリング / 前処理ノート

本ドキュメントは、実験パイプラインの**エンジニアリングおよび前処理**の詳細を、再現性・実装レベルの理解を求める読者に向けて説明するものである。記載内容はすべてリポジトリのソース（`src/cad_synth/preprocessing.py`, `README.md`, `configs/report.yaml`, `SPEC.md`）に基づく。

## 1. パイプライン全体像

エンドツーエンドの処理は以下の流れで進む。

- **データ読み込み** — `src/cad_synth/data.py` が `data/raw/` のローカルスナップショット（`z_alizadeh_sani.xlsx`/`.csv`）を優先し、なければ `ucimlrepo.fetch_ucirepo(id=412)` を試行する。
- **特徴量型判定** — `detect_feature_types` により、各カラムを数値/カテゴリ/削除に分類する（§2）。
- **fold 分割** — `RepeatedStratifiedKFold`（5×5, `random_state=42`）で層化交差検証の fold を生成する。
- **fold 内前処理** — `build_preprocessor` が生成する `ColumnTransformer` を、**各 training fold 内でのみ** fit する（§3）。
- **リサンプリング/合成** — SMOTE 系または SDV 合成生成器を training fold 内で適用し、少数クラスを拡張する（§5）。
- **学習** — 拡張後の training データで分類器を学習する。
- **評価** — 一切拡張・前処理の学習に使われていない test fold で評価する。

**重要:** fold 分割**以降のあらゆる処理**（補完・エンコーディング・スケーリング・リサンプリング・合成・閾値調整・校正）は、各 training fold の内側でのみ fit される。CV split より前に全データへ適用することはない（§4）。

## 2. 特徴量型の自動判定

`detect_feature_types(X, max_categorical_cardinality=12)` は各カラムを次のルールで分類する。

- **削除**: ユニーク値が1以下（分散ゼロ）のカラムは削除する（例: `Exertional CP`）。
- **カテゴリ**: 非数値（文字列）のカラム。または、数値であっても**低カーディナリティかつ整数コード化**されたカラム（ユニーク値が `max_categorical_cardinality`（=12）以下で、値がすべて整数）。
- **数値**: 上記に該当しない数値カラム。

**なぜこの判定が必要か:**

- DM/HTN のような二値フラグは値を {0,1} に保つ必要がある。
- これらを数値として扱うと、素の SMOTE が補間して小数値を生成してしまう。
- 同様に SDV は連続値としてモデル化してしまう。
- したがって、意味的にカテゴリなものは明示的にカテゴリとして宣言する。

**結果:** 数値 20 / カテゴリ 34 / 削除 1。

## 3. 前処理パイプライン（モデル別）

`build_preprocessor(model_name, schema)` は、モデルの系統に応じた**未 fit の** `ColumnTransformer` を返す。

- **ツリー系モデル**（`random_forest`, `xgboost`）:
  - 数値: `SimpleImputer(strategy="median")` による中央値補完。
  - カテゴリ: `SimpleImputer(strategy="most_frequent")`（最頻値補完）+ `OneHotEncoder(handle_unknown='ignore')`。
- **スケーリング系モデル**（`logistic_regression`, `svm_rbf`）:
  - 上記に加えて、数値に `StandardScaler` を適用する。
- `ColumnTransformer` は `remainder='drop'` を指定し、変換対象外のカラムは破棄する。

補完は中央値/最頻値で行うが、本データセットは実質的に完全（欠損なし）であるため、補完はセーフティネットとして機能する。

## 4. リーク防止（設計上の保証）

- 補完・エンコーディング・スケーリング・リサンプリング・合成生成・閾値調整・確率校正は、**すべて各 training fold 内でのみ** fit する。
- test fold は、拡張・前処理の学習に一切使用されない。
- 合成生成器（synthesizer）は **fold ごとに1回**学習し、その fold 内の複数モデル間で**再利用**する（モデルごとに再学習しない）。
- 交差検証は `RepeatedStratifiedKFold`（5分割 × 5反復, `random_state=42`）。

## 5. 合成データ生成の設定

**SDV 合成生成器:**

- `gaussian_copula` — 古典的な統計モデル。
- `ctgan` — `epochs=150`, `batch_size=60`。
- `tvae` — `epochs=150`, `batch_size=60`。
- 生成の試行上限は `max_sample_attempts=20`。

**SMOTE 系:**

- `smote`, `smotenc`（混在型を認識）, `borderline_smote`, `adasyn`。

**共通設定:**

- サンプリング比率は `1.0`（少数クラスを多数クラスと同数まで拡張してバランスさせる）。
- 合成生成器は**少数クラスの行のみ**を生成する。

## 6. 再現性と実行

- 環境は **uv** + `pyproject.toml` + `uv.lock` により完全に固定される。
- `random_state=42` により fold 分割・生成を固定。

**主なコマンド:**

```bash
uv sync --extra dev
uv run python experiments/run_experiment.py --config configs/report.yaml   # 約20分
uv run python experiments/build_report_html.py
```

**出力レイアウト（`outputs/` 配下）:**

- `metrics/` — `fold_metrics.csv`, `aggregate_metrics.csv`, `method_model_summary.csv`, `statistical_tests.csv`, `synthetic_quality.csv`, `fold_predictions.csv`。
- `figures/` — 各種箱ひげ図・EDA 図。
- `synthetic_samples/` — `fold_0_<method>_r1.0.csv`。
- `reports/` — `experiment_report.md`, `data_profile.md`, `experiment_report.html`。

## 7. 技術スタック

- **Python**。
- **scikit-learn** — `Pipeline` / `ColumnTransformer` / `SimpleImputer` / `OneHotEncoder` / `StandardScaler`、および `RepeatedStratifiedKFold`。
- **imbalanced-learn** — SMOTE 系（`smote`, `smotenc`, `borderline_smote`, `adasyn`）。
- **SDV** — 合成生成器（`gaussian_copula`, `ctgan`, `tvae`）。
- **SDMetrics** — 合成データの忠実度（fidelity）評価。
- **scipy** — 統計比較（Wilcoxon）。
- **matplotlib** — 図の生成。
- **pandas / numpy** — データ操作。
- **uv** — 環境管理。
