# cad-imbalance-synth — SMOTE vs Synthetic Data Generation on Z-Alizadeh Sani

Leakage-safe comparison of **SMOTE-family oversampling** and **tabular synthetic
data generation** (Gaussian Copula / CTGAN / TVAE) for imbalanced classification
on the **Z-Alizadeh Sani coronary artery disease dataset** (303 patients).

> ⚠️ This is a **comparative ML benchmark on a public dataset**. No claim of
> diagnostic validity, clinical usefulness, deployability, or patient-level
> privacy protection is made. See *Limitations*.

## 1. Project overview

The dataset has 303 records and ~54 features, with class counts **CAD = 216 /
Normal = 87**. The minority class is therefore **`Normal`**, not `CAD`. We model
the minority (`Normal`) as the positive class (`label_orientation:
normal_positive`) and frame the task as *imbalanced tabular resampling*, not
"disease detection sensitivity".

We compare, under identical repeated stratified cross-validation:

- **No augmentation**: `none`, `class_weight_balanced`
- **SMOTE family**: `smote`, `smotenc`, `borderline_smote`, `adasyn`
  (+ `random_oversampling`, `svm_smote`, `smote_tomek`, `smote_enn` in `full`)
- **Synthetic generation (SDV)**: `gaussian_copula`, `ctgan`, `tvae`

across `logistic_regression`, `random_forest`, `xgboost` (+ `lightgbm`,
`svm_rbf` in `full`), measuring classification performance, calibration,
synthetic-data fidelity, and memorization/privacy proxies.

The central question (hypotheses H1–H3): on only 303 records, do deep generators
(CTGAN/TVAE) beat the lightweight statistical generator (Gaussian Copula) or
classical SMOTE — or does small-data instability dominate?

## 2. Dataset acquisition

Primary source is UCI ML Repository id **412** (Z-Alizadeh Sani). The loader
(`src/cad_synth/data.py`) tries, in order:

1. A **local raw snapshot** in `data/raw/` (`z_alizadeh_sani.xlsx`/`.csv`).
2. `ucimlrepo.fetch_ucirepo(id=412)` if network access is available.

> Note: some execution environments block `archive.ics.uci.edu` at the network
> policy. This repo therefore ships a local snapshot taken from a public mirror
> whose record count (303) and class structure (Cad 216 / Normal 87) match UCI
> exactly. To refresh from UCI where allowed:
> `python -c "from ucimlrepo import fetch_ucirepo; fetch_ucirepo(id=412)"`.

## 3. Setup

Reproducible environment via **[uv](https://docs.astral.sh/uv/)** with fully
pinned versions (`pyproject.toml` + `uv.lock`):

```bash
uv sync --extra dev          # creates .venv from the pinned lockfile
uv run python -c "import cad_synth; print(cad_synth.__version__)"
```

pip fallback (also pinned):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 4. How to run the fast experiment (smoke test)

```bash
uv run python experiments/run_single.py --task profile       # data profile
uv run python experiments/run_experiment.py --config configs/fast.yaml
```

`fast.yaml` (3×2 CV, 4 methods, 2 models) finishes in well under a minute and
satisfies the minimum acceptance criteria.

## 5. How to run the full experiment

```bash
# Comprehensive run used for the shipped report (5x5 CV, 9 methods, 3 models,
# incl. CTGAN/TVAE) — ~10 minutes:
uv run python experiments/run_experiment.py --config configs/report.yaml

# Canonical heavier configs:
uv run python experiments/run_experiment.py --config configs/default.yaml  # 5x10, 3 ratios
uv run python experiments/run_experiment.py --config configs/full.yaml     # 5x20, full grid

# Summaries:
uv run python experiments/summarize_results.py --input outputs/metrics/fold_metrics.csv
```

Outputs land in `outputs/`:

```
outputs/
  metrics/   fold_metrics.csv, aggregate_metrics.csv, method_model_summary.csv,
             statistical_tests.csv, synthetic_quality.csv, fold_predictions.csv
  figures/   pr_auc_boxplot.png, roc_auc_boxplot.png, brier_score_boxplot.png, ...
  synthetic_samples/  fold_0_<method>_r1.0.csv
  reports/   experiment_report.md, data_profile.md, experiment_report.html
```

### Build the HTML report

```bash
uv run python experiments/build_report_html.py
# -> outputs/reports/experiment_report.html  (standalone, figures embedded)
```

### View on GitHub Pages

A snapshot of the report is published at `docs/index.html`. Enable it once via
**Settings → Pages → Build and deployment → Source: "Deploy from a branch" →
Branch: `main` / `/docs` → Save**. It will then be served at:

```
https://gghatano.github.io/smote-vs-sdg/
```

To refresh the published page after a new run: `cp outputs/reports/experiment_report.html docs/index.html` and commit.

## 6. How to interpret results

The primary metric is **PR-AUC (Average Precision)** — appropriate when the
positive class is the minority. The report classifies the outcome into one of
four patterns (SPEC §24):

| Pattern | Meaning |
|---|---|
| **A** | Gaussian Copula > SMOTE → lightweight statistical synthesis wins on small data |
| **B** | CTGAN / TVAE > SMOTE → deep generators capture non-linear dependence (check memorization) |
| **C** | SMOTE remains best → deep generators are data-starved at n=303 |
| **D** | class_weight / threshold tuning best → classifier-side imbalance handling suffices |

Read improvements against confidence intervals: a few-thousandths PR-AUC gap that
sits inside overlapping CIs is **no reliable difference** at n=303. The paired
Wilcoxon table (`statistical_tests.csv`) compares each method to SMOTE per fold;
because CV folds are not independent, treat p-values as indicative.

The synthetic-quality section separates **fidelity** (does the synthetic data
look real?) from **utility** (does it help the classifier?) — these can diverge
(H4) — and reports **memorization proxies** (exact-duplicate rate,
distance-to-closest-record) because deep generators on tiny data can copy rows.

## 7. Limitations

- **Small dataset (n=303)**: CTGAN/TVAE are data-starved; their results are
  treated cautiously, with duplicate / nearest-neighbour inspection.
- **Class orientation**: the minority is `Normal`, so oversampling does **not**
  directly improve CAD-detection sensitivity. A `cad_positive` orientation is
  available as a sensitivity analysis.
- **No formal privacy guarantee**: privacy numbers are proxies, not DP bounds,
  and we do not run a real membership-inference attack.
- **No clinical claims**: public-benchmark ML comparison only.

## Leakage prevention (design guarantee)

All imputation, encoding, scaling, resampling, synthetic generation, threshold
tuning and calibration are fit **inside each training fold only**; the test fold
is never seen during augmentation or preprocessing. Synthesizers are fit on the
training fold and reused across models (never re-fit per model). See SPEC §19.

## Repository layout

```
configs/         fast.yaml, default.yaml, report.yaml, full.yaml
src/cad_synth/   data, preprocessing, split, models, samplers, synthesizers,
                 evaluation, calibration, privacy, reporting, utils
experiments/     run_experiment.py, run_single.py, summarize_results.py,
                 build_report_html.py
tests/           test_data, test_preprocessing, test_samplers, test_evaluation
outputs/         metrics, figures, synthetic_samples, reports
```

See `SPEC.md` for the full specification.
