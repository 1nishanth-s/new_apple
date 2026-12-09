# BuildMate — Machine Learning & Workload Scoring Documentation

## 1. Production Regression Pipelines

| Property | CPU Pipeline | GPU Pipeline |
| --- | --- | --- |
| Target Metric | Cinebench R23 Multi-Core Points | 3DMark Time Spy Graphics Score |
| Serialized Artifact | `experiments/performance_prediction/models/best_cpu_pipeline.joblib` | `experiments/performance_prediction/models/best_gpu_pipeline.joblib` |
| Metadata File | `experiments/performance_prediction/models/cpu_model_metadata.json` | `experiments/performance_prediction/models/gpu_model_metadata.json` |
| Algorithm | `Gradient Boosting` (CPU empirical regressor; fallback `Ridge`) | `Ridge Regression (alpha=0.1)` |
| Training Samples & Groups | `208` samples · `11` socket groups | `160` samples · `45` physical silicon die groups |
| Predictive Features | `cores`, `threads`, `boost_clock_ghz`, `base_clock_ghz`, `tdp_w`, `brand`, `socket`, `ram_type` + engineered (`threads_per_core`, `cores_x_boost`, `threads_x_boost`, `log_cores`, `is_ddr5_platform`, `tdp_per_core`) | `vram_gb`, `memory_bus_width_bits`, `memory_bandwidth_gbps`, `base_clock_mhz`, `boost_clock_mhz`, `board_power_w`, `architecture`, `chipmaker`, `memory_type` + engineered (`bw_power_geom`, `clock_power_prod`, `log_bandwidth`, `power_per_gb`, `clock_power_sqrt`, `log_power`) |
| Leakage Guardrails | Strictly excludes price, seller, URLs, `component_id`, `benchmark_id`, and targets | Strictly excludes price, seller, URLs, `component_id`, `benchmark_id`, and targets |
| GroupKFold CV | `5-Fold`: R² = **0.8748** · MAE = **3,552.4** pts (Ridge `alpha=25.0`) | `4-Fold`: R² = **0.9523** · MAE = **1,647.7** pts · RMSE = **2,088.8** pts |
| Group Holdout (`GroupShuffleSplit`) | See `reports/model_evaluation_report.md` | R² = **0.9243** · MAE = **1,245.2** pts · RMSE = **1,624.1** pts (`31` samples) |

Active model cards and diagnostic plots reside in [experiments/performance_prediction/reports/](../experiments/performance_prediction/reports/model_evaluation_report.md):
- [cpu_model_card.md](../experiments/performance_prediction/reports/cpu_model_card.md)
- [gpu_model_card.md](../experiments/performance_prediction/reports/gpu_model_card.md)
- [model_evaluation_report.md](../experiments/performance_prediction/reports/model_evaluation_report.md)

## 2. Prediction Coverage & Reliability Classification (`reliability.py`)

Using `experiments/performance_prediction/models/reliability_profiles.json` and read-only training distribution evidence:
- `SUPPORTED`: Well-represented categorical values (`>= 5` training observations across all `13` GPU architectures and all `5` memory types) plus numeric specs within `[p05, p95]`, OR within the strict central 95% interior `(p025, p975)` and `(min, max)` interior for low-leverage numeric features (`oof_perm_r2_drop_mean < 0.05`, e.g. GPU `base_clock_mhz`/`boost_clock_mhz` and CPU `base_clock_ghz`) backed by `>= 5` tail observations (`151 / 168` active GPUs; `105 / 139` active CPUs).
- `LIMITED EVIDENCE`: Numeric features within observed `[min, max]` bounds lying in high-leverage or boundary tails (`575W` / `1792 GB/s` / `512-bit` RTX 5090, `2800 MHz` max-boundary Arc B580 OC, `32–48 GB` workstation VRAM, `64/96-bit` / `<=70W` / `2GB` / `<=124 GB/s` ultra-budget GPUs: `17 / 168` active GPUs; HEDT Threadripper `32/64`-core / `350W`, Celeron/Pentium `2`-core / `46W`, or high-leverage CPU boost/TDP/boundary tails: `34 / 139` active CPUs) or sparse categories (`< 5` observations, e.g., `sTRX4`).
- `OUTSIDE TRAINING RANGE`: Valid specification vector extrapolating outside documented `[min, max]` training bounds or unseen categorical values (`0 / 168` active GPUs; `0 / 139` active CPUs).
- `UNSUPPORTED`: Missing required specifications or non-positive prediction; BuildMate never fabricates specs (`168 / 168` production catalog GPUs and `139 / 139` production catalog CPUs covered; archived unenriched hardware honestly remains `UNSUPPORTED`).

## 3. Workload-Aware Performance Scoring (`workload_scoring.py`)

Normalization version `v1.1-p05-p95-clipped` maps CPU and GPU predicted scores onto `[0, 100]` using clipped p05–p95 bounds (`CPU: 3,539.5–43,495.5`, `GPU: 3,541.8–29,669.2`) and computes weighted workload indices:
- **Gaming:** `0.30 × CPU_index + 0.70 × GPU_index`
- **Productivity:** `0.70 × CPU_index + 0.30 × GPU_index`
- **General Purpose:** `0.50 × CPU_index + 0.50 × GPU_index`

## 4. Reproducing Datasets & Running Inference

```powershell
# Verify dataset generation matches metadata SHA-256 checksums
.\.venv\Scripts\python.exe scripts\ml\prepare_ml_datasets.py

# Run CPU & GPU prediction smoke tests
.\.venv\Scripts\python.exe experiments\performance_prediction\inference.py
```
