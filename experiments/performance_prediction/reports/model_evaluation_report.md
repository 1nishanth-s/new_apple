# BuildWise-AI — ML Model Evaluation, Reliability & Explainability Report

## 1. Project and Model Overview

BuildWise-AI uses two supervised scikit-learn regression pipelines to estimate empirical benchmark performance for CPUs and GPUs when direct benchmark measurements are unavailable or for side-by-side upgrade comparisons. Both production pipelines use regularized linear regression (Ridge Regression) paired with leakage-safe preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`).

- **CPU Model:** `buildwise_cpu_perf_regressor_v1` — Ridge Regression (\(\alpha = 0.9\)) predicting **Cinebench R23 Multi-Core Score (pts)**.
- **GPU Model:** `buildwise_gpu_perf_regressor_v1` — Ridge Regression (\(\alpha = 0.1\)) predicting **3DMark Time Spy Graphics Score (pts)**.

---

## 2. CPU Training Dataset Description

- **Source File:** `experiments/performance_prediction/data/cpu_training_dataset.csv`
- **Observations:** **208** CPUs with verified Cinebench R23 Multi-Core scores.
- **Validation Groups (`group_id`):** **11** platform/socket families (`amd_am4, amd_am5, amd_str4, amd_str5, amd_strx4, amd_swrx8, intel_lga1151, intel_lga1200, intel_lga1700, intel_lga1851, intel_lga2066`).
- **Missing Data:** `base_clock_ghz` has 0 missing entries; imputed using training-fold median inside `Pipeline`.

---

## 3. GPU Training Dataset Description

- **Source File:** `experiments/performance_prediction/data/gpu_training_dataset.csv`
- **Observations:** **160** GPUs with verified 3DMark Time Spy Graphics scores.
- **Validation Groups (`group_id`):** **45** physical silicon die families (`amd_polaris_p10, amd_polaris_p12, amd_polaris_p20, amd_polaris_p21, amd_polaris_p30, amd_rdna1_navi10, amd_rdna1_navi14, amd_rdna2_navi21, amd_rdna2_navi22, amd_rdna2_navi23, amd_rdna2_navi24, amd_rdna3_navi31, amd_rdna3_navi32, amd_rdna3_navi33, amd_rdna4_navi44, amd_rdna4_navi48, intel_acm_g10, intel_acm_g11, intel_bmg_g21, nvidia_ada_ad102, nvidia_ada_ad103, nvidia_ada_ad104, nvidia_ada_ad106, nvidia_ada_ad107, nvidia_ampere_ga102, nvidia_ampere_ga104, nvidia_ampere_ga106, nvidia_ampere_ga107, nvidia_blackwell_gb202, nvidia_blackwell_gb203, nvidia_blackwell_gb205, nvidia_blackwell_gb206, nvidia_blackwell_gb207, nvidia_maxwell_gm200, nvidia_maxwell_gm204, nvidia_maxwell_gm206, nvidia_pascal_gp102, nvidia_pascal_gp104, nvidia_pascal_gp106, nvidia_pascal_gp107, nvidia_turing_tu102, nvidia_turing_tu104, nvidia_turing_tu106, nvidia_turing_tu116, nvidia_turing_tu117`).
- **Coverage Note:** Covers NVIDIA (Blackwell, Ada Lovelace, Ampere, Turing, Pascal, Maxwell), AMD (RDNA 4, RDNA 3, RDNA 2, RDNA 1, Polaris), and Intel (Xe2-HPG, Xe-HPG), with sparse coverage (`< 5` samples) on legacy/single-die families (None).

---

## 4. Input Features

- **CPU Numeric (5 + 6 engineered interactions):** `cores`, `threads`, `boost_clock_ghz`, `base_clock_ghz`, `tdp_w`
- **CPU Categorical (3):** `brand`, `socket`, `ram_type`
- **GPU Numeric (6):** `vram_gb`, `memory_bus_width_bits`, `memory_bandwidth_gbps`, `base_clock_mhz`, `boost_clock_mhz`, `board_power_w`
- **GPU Categorical (3):** `architecture`, `chipmaker`, `memory_type`

---

## 5. Prediction Targets

- **CPU Target:** `cinebench_r23_multi_core_score` (Cinebench R23 Multi-Core Score, in `pts`, range 1,380 – 115,279 pts).
- **GPU Target:** `timespy_graphics_score` (3DMark Time Spy Graphics Score, in `pts`, range 1,115 – 51,736 pts).

---

## 6. Model Algorithms and Hyperparameters

- **CPU Pipeline:** `ColumnTransformer` -> `Ridge(alpha=0.9, random_state=42)`.
- **GPU Pipeline:** Same leakage-safe `ColumnTransformer` -> `Ridge(alpha=0.1, random_state=42)`.

---

## 7. Train/Validation Split Methodology

- **Cross-Validation:** `GroupKFold` (`n_splits=5` for CPU, `n_splits=4` for GPU) on `group_id`.
- **Holdout Evaluation:** `GroupShuffleSplit` (`test_size=0.20`, `random_state=42`) on `group_id`.

---

## 8. Group Leakage Prevention

- All preprocessing transformers (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) are fitted **exclusively inside each training fold** and never on the full dataset.
- Every CV fold and holdout split is programmatically verified via `verify_no_group_leakage` (`train_groups.isdisjoint(val_groups)`), guaranteeing that no CPU socket platform or GPU silicon die leaks across train and validation partitions.

---

## 9. Cross-Validation Results

| Model | CV Folds | CV R² (Mean ± Std) | CV MAE (Mean ± Std) | CV RMSE (Mean ± Std) | OOF R² | OOF MAE |
|---|---:|---:|---:|---:|---:|---:|
| CPU Ridge (alpha=0.9) | 5 | 0.8748 ± 0.0886 | 3,552.4 ± 1,853.7 | 4,811.0 ± 2,716.0 | 0.9018 | 3,451.4 |
| GPU Ridge (alpha=0.1) | 4 | 0.9523 ± 0.0186 | 1,647.7 ± 348.7 | 2,088.8 ± 481.4 | 0.9652 | 1,647.7 |

---

## 10. Holdout Metrics

| Model | Train / Test Samples | Held-Out Groups | Holdout MAE | Holdout RMSE | Holdout R² |
|---|---:|---|---:|---:|---:|
| CPU Ridge (alpha=0.9) | 143 / 65 | `amd_am4, amd_swrx8, intel_lga1851` | 1,917.7 | 3,044.2 | 0.9502 |
| GPU Ridge (alpha=0.1) | 129 / 31 | `amd_polaris_p30, amd_rdna2_navi22, amd_rdna3_navi32, nvidia_ampere_ga104, nvidia_ampere_ga106, nvidia_maxwell_gm206, nvidia_pascal_gp107, nvidia_turing_tu104, nvidia_turing_tu116` | 1,245.2 | 1,624.1 | 0.9243 |

**GPU Holdout Note:** On the deterministic `GroupShuffleSplit(random_state=42)` holdout across 31 held-out GPUs (`amd_polaris_p30, amd_rdna2_navi22, amd_rdna3_navi32, nvidia_ampere_ga104, nvidia_ampere_ga106, nvidia_maxwell_gm206, nvidia_pascal_gp107, nvidia_turing_tu104, nvidia_turing_tu116`, target std **5,904.0 pts** vs full dataset std **11,483.0 pts**), GPU Ridge achieves Holdout R² = **0.9243** and Holdout MAE = **1,245.2 pts** (vs DummyRegressor MAE = 6,580.7 pts).

---

## 11. Baseline Comparisons (DummyRegressor Mean)

| Model | Ridge CV MAE | Dummy CV MAE | Ridge Holdout MAE | Dummy Holdout MAE | Ridge CV R² | Dummy CV R² |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 3,552.4 | 13,045.8 | 1,917.7 | 12,132.7 | 0.8748 | -0.9652 |
| GPU | 1,647.7 | 9,384.9 | 1,245.2 | 6,580.7 | 0.9523 | -0.4999 |

---

## 12. Actual vs Predicted Plots

Generated from out-of-fold GroupKFold validation predictions in `experiments/performance_prediction/reports/`:
- `cpu_actual_vs_predicted.svg`
- `gpu_actual_vs_predicted.svg`

---

## 13. Residual Analysis

Generated from out-of-fold GroupKFold validation residuals (`actual - predicted`):
- `cpu_residuals.svg` & `cpu_error_distribution.svg` — CPU OOF MAE: **3,451.4 pts**, 80th percentile abs error: **6,070.3 pts**.
- `gpu_residuals.svg` & `gpu_error_distribution.svg` — GPU OOF MAE: **1,647.7 pts**, 80th percentile abs error: **2,794.7 pts**.

---

## 14. Feature Importance Results

### CPU Feature Importance (Grouped OOF Permutation + Ridge Coefficients)

| feature | feature_type | encoded_levels | oof_perm_r2_drop_mean | oof_perm_r2_drop_std | oof_perm_mae_increase | ridge_coef_signed | ridge_coef_magnitude |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cores | numeric | 1 | 0.3592 | 0.2835 | 3,591.8 | 0.6000 | 0.6000 |
| boost_clock_ghz | numeric | 1 | 0.1504 | 0.1252 | 1,729.8 | 0.1000 | 0.1000 |
| tdp_w | numeric | 1 | 0.0900 | 0.0425 | 1,366.1 | 0.1000 | 0.1000 |
| threads | numeric | 1 | 0.0802 | 0.0573 | 930.0 | 0.1000 | 0.1000 |
| base_clock_ghz | numeric | 1 | 0.0183 | 0.0170 | 263.8 | 0.0000 | 0.0000 |
| brand | categorical (grouped) | 2 | 0.0059 | 0.0108 | 130.7 | nan | 0.0000 |
| socket | categorical (grouped) | 11 | 0.0000 | 0.0000 | 0.0000 | nan | 0.0000 |
| ram_type | categorical (grouped) | 3 | -0.0063 | 0.0354 | 106.5 | nan | 0.0000 |

### GPU Feature Importance (Grouped OOF Permutation + Ridge Coefficients)

| feature | feature_type | encoded_levels | oof_perm_r2_drop_mean | oof_perm_r2_drop_std | oof_perm_mae_increase | ridge_coef_signed | ridge_coef_magnitude |
| --- | --- | --- | --- | --- | --- | --- | --- |
| memory_bandwidth_gbps | numeric | 1 | 0.7154 | 0.1148 | 5,096.0 | 5,242.2 | 5,242.2 |
| board_power_w | numeric | 1 | 0.2251 | 0.0462 | 2,585.5 | -4,782.2 | 4,782.2 |
| architecture | categorical (grouped) | 13 | 0.2181 | 0.1323 | 2,172.2 | nan | 14,608.7 |
| memory_bus_width_bits | numeric | 1 | 0.0517 | 0.0490 | 574.4 | -286.9 | 286.9 |
| boost_clock_mhz | numeric | 1 | 0.0353 | 0.0288 | 419.7 | -5,203.4 | 5,203.4 |
| memory_type | categorical (grouped) | 5 | 0.0088 | 0.0065 | 174.8 | nan | 1,890.7 |
| chipmaker | categorical (grouped) | 3 | 0.0086 | 0.0146 | 72.3 | nan | 1,117.1 |
| vram_gb | numeric | 1 | 0.0033 | 0.0075 | 47.8 | 499.2 | 499.2 |
| base_clock_mhz | numeric | 1 | 0.0009 | 0.0034 | 36.5 | 353.5 | 353.5 |

**Interpretation Caveats:**
- Feature importance reflects statistical association within the available training dataset, **not** physical causation.
- Hardware specifications are strongly collinear (e.g., CPU `cores` and `threads`; GPU `memory_bus_width_bits`, `memory_bandwidth_gbps`, and `vram_gb`). Permuting one correlated feature can underestimate shared variance or shift weight between correlated columns.

---

## 15. Prediction Reliability Methodology

At inference time, `experiments/performance_prediction/reliability.py` classifies each prediction into one of four categories using observed training distributions (no fabricated confidence probabilities):
1. **SUPPORTED:** All required features present, numeric specs within `[p05, p95]` (or within the strict central 95% interior `(p025, p975)` and `[min, max]` interior on low-leverage numeric features whose grouped OOF permutation R² drop `< 0.05` when backed by `>= 5` tail observations), and categorical values observed with at least 5 training samples.
2. **LIMITED EVIDENCE:** Specs are within `[min, max]` and categories are known, but optional fields were median-imputed, primary/boundary numeric values lie outside supported thresholds (tail `p05`/`p95` on primary drivers, boundary endpoints/ties, or `< 5` tail samples), or a category has `< 5` training observations (e.g. `sTRX4` HEDT CPU sockets, `RTX 5090`, `32–48 GB` workstation GPUs, `64/96-bit` entry GPUs, or `2800 MHz` max-boundary factory OC cards).
3. **OUTSIDE TRAINING RANGE:** Numeric values fall outside observed `[min, max]` bounds, categorical values were unseen during training, or linear extrapolation hits a non-positive boundary.
4. **UNSUPPORTED:** Required features are missing/invalid, model artifact is unavailable, or component category is not CPU/GPU.

---

## 16. Limitations

1. **Linear Extrapolation:** Ridge regression assumes additive linear scaling in feature space; extreme core counts or unseen architectures can extrapolate inaccurately.
2. **GPU Sample Size & Sparse Dies:** 160 GPU observations across 45 silicon dies; sparse architectures (None, `< 5` samples) still carry elevated cross-architecture uncertainty (`LIMITED EVIDENCE`).
3. **Unmodeled Hardware Factors:** Cache sizes (e.g. AMD 3D V-Cache), shader/CUDA core counts, and power-limit throttling are not explicit features in the current schema.

---

## 17. Model Version Information

- **CPU Model:** `buildwise_cpu_perf_regressor_v1` | Artifact SHA-256: `48be5fa829e70463...` | Trained: `2026-12-08T04:28:16.899677+00:00`
- **GPU Model:** `buildwise_gpu_perf_regressor_v1` | Artifact SHA-256: `298178c5adc04c6c...` | Trained: `2026-12-09T00:21:01.271925+00:00`
