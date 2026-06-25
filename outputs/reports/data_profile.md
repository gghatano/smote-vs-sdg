# Data Profile — Z-Alizadeh Sani CAD Dataset

**Source:** `data/raw/z_alizadeh_sani.xlsx` · **Patients:** 303 · **Columns:** 56 (55 features + target `Cath`)
**Missing values:** 0 (dataset is fully complete — no imputation required).

## 1. Structure and column types

- **Shape:** 303 rows × 56 columns.
- **Dtypes as loaded:** 22 `object` (string) columns, 34 numeric (`int64`/`float64`).
- For modelling, columns split into:
  - **Continuous numeric (21):** Age, Weight, Length, BMI, BP, PR, FBS, CR, TG, LDL, HDL, BUN, ESR, HB, K, Na, WBC, Lymph, Neut, PLT, EF-TTE.
  - **Categorical / binary (34):** 22 string columns (Sex, Obesity, CRF, CVA, Airway disease, Thyroid Disease, CHF, DLP, Dyspnea, Atypical, Nonanginal, Exertional CP, LowTH Ang, VHD, BBB, murmurs, LVH, etc.) plus 11 integer-coded binary flags (DM, HTN, Current Smoker, EX-Smoker, FH, Edema, Typical Chest Pain, Q Wave, St Elevation, St Depression, Tinversion). Function Class (0–3) and Region RWMA (0–4) are low-cardinality ordinal integers; VHD and BBB are multi-level strings.

These integer-coded binary flags are **numeric in dtype but categorical in meaning** — they must be flagged as categorical for any SMOTE/synthesis pipeline so values stay in {0,1}.

## 2. Target distribution and imbalance

| Class | n | Share |
|-------|----|-------|
| Cad (majority) | 216 | 71.3% |
| Normal (minority / positive) | 87 | 28.7% |

**Imbalance ratio ≈ 2.48 : 1** (Cad : Normal). `Normal` is the minority class and is treated as the positive class in the downstream experiment. This is the class oversampling/synthesis must augment.

## 3. Key numeric features by class

mean ± std overall, then per class, with Cohen's *d* (Cad − Normal). |d| > 0.5 ≈ medium separation.

| Feature | Mean | Std | Cad mean | Normal mean | Cohen's d |
|---------|------|-----|----------|-------------|-----------|
| Age    | 58.90 | 10.39 | 61.25 | 53.06 | **+0.84** |
| BMI    | 27.25 | 4.10  | 27.05 | 27.75 | -0.17 |
| BP     | 129.55| 18.94 | 132.41| 122.47| **+0.54** |
| FBS    | 119.18| 52.08 | 125.97| 102.34| +0.46 |
| LDL    | 104.64| 35.40 | 104.12| 105.95| -0.05 |
| HDL    | 40.23 | 10.56 | 39.95 | 40.94 | -0.09 |
| TG     | 150.34| 97.96 | 159.07| 128.68| +0.31 |
| EF-TTE | 47.23 | 8.93  | 45.91 | 50.52 | **-0.53** |
| ESR    | 19.46 | 15.94 | 21.26 | 14.99 | +0.40 |
| HB     | 13.15 | 1.61  | 13.11 | 13.26 | -0.09 |

**Best numeric separators:** Age (Cad patients ~8 yrs older), low EF-TTE (reduced ejection fraction in Cad), elevated BP, and elevated FBS/ESR. LDL, HDL, HB, BMI show essentially no class separation.

## 4. Key categorical / binary features by class

Prevalence (% positive) overall and within each class.

| Feature | Overall % | Cad % | Normal % |
|---------|-----------|-------|----------|
| Sex = Male | 58.1 | 60.2 | 52.9 |
| DM = 1 | 29.7 | 37.0 | 11.5 |
| HTN = 1 | 59.1 | 68.1 | 36.8 |
| **Typical Chest Pain = 1** | 54.1 | **71.3** | **11.5** |
| Current Smoker = 1 | 20.8 | 22.7 | 16.1 |
| FH = 1 | 15.8 | 16.7 | 13.8 |
| **Region RWMA > 0** | 28.4 | **38.0** | **4.6** |

**Strongest categorical separators:** Typical Chest Pain (71% in Cad vs 12% in Normal) and Region RWMA > 0 (38% vs 5%) are by far the most discriminative single features in the dataset. DM and HTN are also markedly more prevalent in Cad. Sex, smoking and family history are weak separators.

## 5. Numeric correlations

Most numeric features are weakly correlated. Pairs with |r| ≥ 0.4:

| Pair | r |
|------|----|
| Lymph ↔ Neut | **-0.92** |
| Weight ↔ BMI | +0.73 |
| CR ↔ BUN | +0.51 |
| Weight ↔ Length | +0.46 |

Lymph/Neut are near-perfectly negatively correlated (they are complementary differential-count percentages summing toward ~100), and Weight/BMI are mechanically linked (BMI is derived from Weight and Length). These redundancies matter for correlation-aware synthesizers and for avoiding feature leakage. See `eda_correlation_heatmap.png`.

## 6. Data-quality notes for SMOTE / synthetic generation

- **Mixed feature types.** 22 string categoricals + 11 integer-coded binaries + low-cardinality ordinals (Function Class, Region RWMA, VHD, BBB) mixed with continuous labs. Vanilla SMOTE assumes continuous Euclidean space; it will interpolate fractional values on binary/categorical columns unless SMOTE-NC (or a categorical-aware synthesizer) is used. Encode and declare categorical columns explicitly.
- **One constant column:** `Exertional CP` is 100% 'N' — zero variance, should be dropped (carries no information and breaks some metrics).
- **Several near-constant columns (≥97% one value):** CRF, CVA, Thyroid Disease, CHF (99.7%), Weak Peripheral Pulse, Diastolic Murmur, LowTH Ang (99.3%), Poor R Progression. These rare binaries are hard to reproduce faithfully when synthesizing the minority class and can inflate apparent fidelity; watch for mode-collapse to the majority value.
- **Skewed / heavy-tailed labs with outliers** (IQR rule): TG (16 outliers, max 1050), FBS (30, max 400), Na (15, max 156), ESR, PLT (max 742), WBC (max 18000). Generators may need these constrained or log-handled to avoid implausible synthetic values; SMOTE interpolation will pull samples toward these extremes.
- **Mechanical redundancy:** Weight/Length/BMI and Lymph/Neut encode derivable relationships — synthetic samples that violate them (e.g., BMI inconsistent with Weight/Length) are an easy fidelity check.
- **No missing data**, so generators and SMOTE need no imputation step; differences vs. real data will come purely from the generative model, not from imputation noise.

## Figures
- `outputs/figures/eda_target_distribution.png` — class counts and imbalance.
- `outputs/figures/eda_numeric_by_class.png` — boxplots of 10 key numeric features split by class.
- `outputs/figures/eda_correlation_heatmap.png` — numeric correlation matrix.
