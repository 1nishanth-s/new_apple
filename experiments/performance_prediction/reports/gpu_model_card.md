# Model Card — BuildWise-AI GPU Performance Predictor

- **Model ID:** `buildwise_gpu_perf_regressor_v1`
- **Algorithm:** Ridge Regression (alpha=0.1)
- **Target:** `timespy_graphics_score` (3DMark Time Spy Graphics Score, pts)
- **Trained At (UTC):** `2026-12-11T15:13:27.640582+00:00`
- **Artifact:** `experiments/performance_prediction/models/best_gpu_pipeline.joblib` (SHA-256: `bf0d58efb8a7c5e2adbc70f160b6f569d033192ae9d6730d95cc9911e42635e6`)
- **Dataset:** `gpu_training_dataset.csv` (169 observations, 46 physical silicon die groups, SHA-256: `4f7930e6d9fbabfccae87f8d40afd0aa26745e9f21dc164534bd1c0bae4ccf91`)
- **Features (9 + 6 engineered interactions):** `vram_gb`, `memory_bus_width_bits`, `memory_bandwidth_gbps`, `base_clock_mhz`, `boost_clock_mhz`, `board_power_w`, `architecture`, `chipmaker`, `memory_type`
- **Validation (4-Fold GroupKFold):** R² = 0.9693 ± 0.0117, MAE = 1,537.9 pts, RMSE = 1,877.7 pts (vs Dummy MAE = 9,478.9 pts)
- **Holdout (GroupShuffleSplit, 35 GPUs):** MAE = 1,164.0 pts, RMSE = 1,544.3 pts, R² = 0.9408
- **OOF Error Range:** MAE = 1,534.3 pts, 80th pct abs error = 2,345.6 pts
- **Top Influential Features (OOF Permutation R² Drop):** memory_bandwidth_gbps (+0.681), board_power_w (+0.214), architecture (+0.205)
- **Intended Use & Limitations:** Estimates relative 3DMark Time Spy Graphics performance for discrete desktop GPUs within observed specs (2–48 GB VRAM, 64–512-bit bus, 30–800 W TGP). Covers 169 verified GPUs across 46 dies; sparse architectures (None, `< 5` observations) carry elevated cross-architecture uncertainty (`LIMITED EVIDENCE`).
