# Model Card — BuildWise-AI GPU Performance Predictor

- **Model ID:** `buildwise_gpu_perf_regressor_v1`
- **Algorithm:** Ridge Regression (alpha=0.1)
- **Target:** `timespy_graphics_score` (3DMark Time Spy Graphics Score, pts)
- **Trained At (UTC):** `2026-12-09T00:21:01.271925+00:00`
- **Artifact:** `experiments/performance_prediction/models/best_gpu_pipeline.joblib` (SHA-256: `298178c5adc04c6c3b37b37dac96d9466ffe910eb0cada595e22076ab3d37a4d`)
- **Dataset:** `gpu_training_dataset.csv` (160 observations, 45 physical silicon die groups, SHA-256: `3a30ef819b854f6b9ae9abd256c3a4cf2b5974a4648c0b0c17045da0320ea626`)
- **Features (9 + 6 engineered interactions):** `vram_gb`, `memory_bus_width_bits`, `memory_bandwidth_gbps`, `base_clock_mhz`, `boost_clock_mhz`, `board_power_w`, `architecture`, `chipmaker`, `memory_type`
- **Validation (4-Fold GroupKFold):** R² = 0.9523 ± 0.0186, MAE = 1,647.7 pts, RMSE = 2,088.8 pts (vs Dummy MAE = 9,384.9 pts)
- **Holdout (GroupShuffleSplit, 31 GPUs):** MAE = 1,245.2 pts, RMSE = 1,624.1 pts, R² = 0.9243
- **OOF Error Range:** MAE = 1,647.7 pts, 80th pct abs error = 2,794.7 pts
- **Top Influential Features (OOF Permutation R² Drop):** memory_bandwidth_gbps (+0.715), board_power_w (+0.225), architecture (+0.218)
- **Intended Use & Limitations:** Estimates relative 3DMark Time Spy Graphics performance for discrete desktop GPUs within observed specs (2–48 GB VRAM, 64–512-bit bus, 50–800 W TGP). Covers 160 verified GPUs across 45 dies; sparse architectures (None, `< 5` observations) carry elevated cross-architecture uncertainty (`LIMITED EVIDENCE`).
