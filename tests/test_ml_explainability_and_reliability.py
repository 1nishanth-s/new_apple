"""
BuildWise-AI — Phase 14: ML Evaluation, Reliability, and Explainability Tests

Tests:
- Reproducible CPU and GPU group-aware evaluation metrics & DummyRegressor baselines.
- Group leakage prevention across GroupKFold and GroupShuffleSplit.
- Grouped feature importance (Ridge coefficients + GroupKFold OOF permutation).
- Prediction reliability classification: SUPPORTED, LIMITED EVIDENCE, OUTSIDE TRAINING RANGE, UNSUPPORTED.
- Missing benchmark features, missing categorical coverage, missing model metadata.
- Service and FastAPI integration with reliability metadata and empirical vs predicted distinction.
"""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from experiments.performance_prediction import config
from experiments.performance_prediction.explainability import (
    compute_grouped_feature_importance,
    evaluate_group_cv_and_holdout,
    verify_no_group_leakage,
)
from experiments.performance_prediction.train import (
    build_cpu_engineered_preprocessing_pipeline,
    build_gpu_engineered_preprocessing_pipeline,
)
from experiments.performance_prediction.inference import load_cpu_model, load_gpu_model
from experiments.performance_prediction.reliability import (
    STATUS_LIMITED_EVIDENCE,
    STATUS_OUTSIDE_RANGE,
    STATUS_SUPPORTED,
    STATUS_UNSUPPORTED,
    assess_prediction_reliability,
    load_reliability_profiles,
)
from src.api.main import app
from src.performance_service import PerformancePredictionService, get_performance_service

REPORTS_DIR = config.CURRENT_DIR / "reports"


class Phase14MLEvaluationAndExplainabilityTests(unittest.TestCase):
    """Tests for reproducible evaluation, leakage prevention, and grouped explainability."""

    @classmethod
    def setUpClass(cls):
        cls.cpu_df = pd.read_csv(config.CPU_TRAINING_CSV)
        cls.gpu_df = pd.read_csv(config.GPU_TRAINING_CSV)
        cls.cpu_model = load_cpu_model()
        cls.gpu_model = load_gpu_model()

    def test_01_cpu_evaluation_metrics_and_baseline(self):
        """CPU GroupKFold CV and Holdout metrics beat DummyRegressor with zero leakage."""
        res = evaluate_group_cv_and_holdout(
            df=self.cpu_df,
            numeric_features=config.CPU_NUMERIC_FEATURES,
            categorical_features=config.CPU_CATEGORICAL_FEATURES,
            target_col=config.CPU_TARGET,
            group_col="group_id",
            alpha=25.0,
            n_splits=5,
            preprocessor_builder=build_cpu_engineered_preprocessing_pipeline,
        )
        self.assertEqual(res["sample_count"], 208)
        self.assertEqual(res["group_count"], 11)
        self.assertGreater(res["ridge_cv"]["r2_mean"], 0.85)
        self.assertLess(res["ridge_cv"]["mae_mean"], res["dummy_cv"]["mae_mean"])
        self.assertLess(res["ridge_holdout"]["mae"], res["dummy_holdout"]["mae"])
        self.assertIn("oof_p80_abs_error", res["oof"]["error_quantiles"])

    def test_02_gpu_evaluation_metrics_and_baseline(self):
        """GPU GroupKFold CV beats DummyRegressor on expanded die-isolated dataset."""
        res = evaluate_group_cv_and_holdout(
            df=self.gpu_df,
            numeric_features=config.GPU_NUMERIC_FEATURES,
            categorical_features=config.GPU_CATEGORICAL_FEATURES,
            target_col=config.GPU_TARGET,
            group_col="group_id",
            alpha=0.1,
            n_splits=4,
            preprocessor_builder=build_gpu_engineered_preprocessing_pipeline,
        )
        self.assertEqual(res["sample_count"], 169)
        self.assertEqual(res["group_count"], 46)
        self.assertGreater(res["ridge_cv"]["r2_mean"], 0.85)
        self.assertLess(res["ridge_cv"]["mae_mean"], res["dummy_cv"]["mae_mean"])
        self.assertLess(res["ridge_holdout"]["mae"], res["dummy_holdout"]["mae"])
        self.assertGreater(res["ridge_holdout"]["r2"], 0.85)

    def test_03_group_leakage_prevention_detects_overlap(self):
        """verify_no_group_leakage raises AssertionError if a group spans train and val."""
        df_mock = pd.DataFrame({"group_id": ["g1", "g1", "g2", "g3"]})
        # Clean split should pass
        verify_no_group_leakage(df_mock, np.array([0, 1]), np.array([2, 3]), group_col="group_id")
        # Overlapping group g1 should fail
        with self.assertRaises(AssertionError):
            verify_no_group_leakage(df_mock, np.array([0, 2]), np.array([1, 3]), group_col="group_id")

    def test_04_grouped_feature_importance_cpu_and_gpu(self):
        """Grouped feature importance produces one row per input feature with valid scores."""
        cpu_imp = compute_grouped_feature_importance(
            df=self.cpu_df,
            pipeline=self.cpu_model,
            numeric_features=config.CPU_NUMERIC_FEATURES,
            categorical_features=config.CPU_CATEGORICAL_FEATURES,
            target_col=config.CPU_TARGET,
            group_col="group_id",
            alpha=25.0,
            n_splits=5,
            n_repeats=3,
            preprocessor_builder=build_cpu_engineered_preprocessing_pipeline,
        )
        self.assertEqual(len(cpu_imp), len(config.CPU_PREDICTIVE_FEATURES))
        self.assertIn("cores", cpu_imp["feature"].tolist())
        # Categorical feature socket is grouped into one row
        socket_row = cpu_imp[cpu_imp["feature"] == "socket"].iloc[0]
        self.assertEqual(socket_row["feature_type"], "categorical (grouped)")
        self.assertGreater(socket_row["encoded_levels"], 1)

        gpu_imp = compute_grouped_feature_importance(
            df=self.gpu_df,
            pipeline=self.gpu_model,
            numeric_features=config.GPU_NUMERIC_FEATURES,
            categorical_features=config.GPU_CATEGORICAL_FEATURES,
            target_col=config.GPU_TARGET,
            group_col="group_id",
            alpha=0.1,
            n_splits=4,
            n_repeats=3,
            preprocessor_builder=build_gpu_engineered_preprocessing_pipeline,
        )
        self.assertEqual(len(gpu_imp), len(config.GPU_PREDICTIVE_FEATURES))
        self.assertIn("memory_bandwidth_gbps", gpu_imp["feature"].tolist())

    def test_05_visualizations_and_model_cards_exist(self):
        """Verifies all Phase 14 SVG plots, CSVs, and model cards were generated."""
        expected_files = [
            "cpu_actual_vs_predicted.svg",
            "cpu_residuals.svg",
            "cpu_error_distribution.svg",
            "cpu_feature_importance.svg",
            "gpu_actual_vs_predicted.svg",
            "gpu_residuals.svg",
            "gpu_error_distribution.svg",
            "gpu_feature_importance.svg",
            "cpu_feature_importance_summary.csv",
            "gpu_feature_importance_summary.csv",
            "cpu_model_card.md",
            "gpu_model_card.md",
            "model_evaluation_report.md",
        ]
        for fname in expected_files:
            path = REPORTS_DIR / fname
            self.assertTrue(path.exists(), f"Missing generated report file: {fname}")
            self.assertGreater(path.stat().st_size, 100)


class Phase14ReliabilityAndIntegrationTests(unittest.TestCase):
    """Tests for prediction reliability classification, OOD detection, and API integration."""

    @classmethod
    def setUpClass(cls):
        cls.service = get_performance_service()
        cls.profiles = load_reliability_profiles()
        cls.client = TestClient(app)

    def test_01_supported_cpu_and_gpu_classifications(self):
        """Well-represented in-range CPU and GPU specs are classified as SUPPORTED."""
        cpu_spec = {
            "cores": 8,
            "threads": 16,
            "boost_clock_ghz": 5.0,
            "base_clock_ghz": 3.8,
            "tdp_w": 105,
            "brand": "AMD",
            "socket": "AM5",
            "ram_type": "DDR5",
        }
        rel_cpu = assess_prediction_reliability("cpu", cpu_spec, True, profile=self.profiles["cpu"])
        self.assertEqual(rel_cpu["reliability_status"], STATUS_SUPPORTED)
        self.assertEqual(rel_cpu["coverage_warnings"], [])
        self.assertIsNotNone(rel_cpu["error_range"])

        gpu_spec = {
            "vram_gb": 12.0,
            "memory_bus_width_bits": 192,
            "memory_bandwidth_gbps": 504.0,
            "base_clock_mhz": 1920,
            "boost_clock_mhz": 2475,
            "board_power_w": 200,
            "architecture": "Ada Lovelace",
            "chipmaker": "NVIDIA",
            "memory_type": "GDDR6X",
        }
        rel_gpu = assess_prediction_reliability("gpu", gpu_spec, True, profile=self.profiles["gpu"])
        self.assertEqual(rel_gpu["reliability_status"], STATUS_SUPPORTED)

    def test_02_limited_evidence_sparse_category_and_imputed_field(self):
        """Missing optional base clock or sparse category yields LIMITED EVIDENCE."""
        cpu_imputed = {
            "cores": 6,
            "threads": 12,
            "boost_clock_ghz": 4.6,
            "base_clock_ghz": None,
            "tdp_w": 65,
            "brand": "AMD",
            "socket": "AM4",
            "ram_type": "DDR4",
        }
        rel = assess_prediction_reliability(
            "cpu", cpu_imputed, True, profile=self.profiles["cpu"], imputed_fields=["base_clock_ghz"]
        )
        self.assertEqual(rel["reliability_status"], STATUS_LIMITED_EVIDENCE)
        self.assertTrue(any("base_clock_ghz" in w for w in rel["coverage_warnings"]))

        # All 13 real GPU architectures now have >= 5 observations; test synthetic sparse-category profile logic directly
        sparse_profile = json.loads(json.dumps(self.profiles["gpu"]))
        sparse_profile["categorical_coverage"]["architecture"]["Pascal"] = 4
        gpu_pascal_sparse = {
            "vram_gb": 8.0,
            "memory_bus_width_bits": 256,
            "memory_bandwidth_gbps": 256.0,
            "base_clock_mhz": 1607,
            "boost_clock_mhz": 1683,
            "board_power_w": 180,
            "architecture": "Pascal",
            "chipmaker": "NVIDIA",
            "memory_type": "GDDR5",
        }
        rel_sparse = assess_prediction_reliability("gpu", gpu_pascal_sparse, True, profile=sparse_profile)
        self.assertEqual(rel_sparse["reliability_status"], STATUS_LIMITED_EVIDENCE)
        self.assertTrue(any("sparse" in w.lower() for w in rel_sparse["coverage_warnings"]))

    def test_03_outside_training_range_numeric_and_unseen_category(self):
        """Out-of-range numeric specs or unseen categories yield OUTSIDE TRAINING RANGE."""
        cpu_ood = {
            "cores": 128,  # > max 96
            "threads": 256,  # > max 192
            "boost_clock_ghz": 5.1,
            "base_clock_ghz": 3.5,
            "tdp_w": 350,
            "brand": "AMD",
            "socket": "sTR5",
            "ram_type": "DDR5",
        }
        rel_ood = assess_prediction_reliability("cpu", cpu_ood, True, profile=self.profiles["cpu"])
        self.assertEqual(rel_ood["reliability_status"], STATUS_OUTSIDE_RANGE)
        self.assertTrue(any("outside the observed training range" in w for w in rel_ood["coverage_warnings"]))

        gpu_unseen_cat = {
            "vram_gb": 16.0,
            "memory_bus_width_bits": 256,
            "memory_bandwidth_gbps": 896.0,
            "base_clock_mhz": 2200,
            "boost_clock_mhz": 2600,
            "board_power_w": 300,
            "architecture": "RubinNext",  # genuinely unseen architecture
            "chipmaker": "NVIDIA",
            "memory_type": "HBM3e",  # genuinely unseen memory type
        }
        rel_cat = assess_prediction_reliability("gpu", gpu_unseen_cat, True, profile=self.profiles["gpu"])
        self.assertEqual(rel_cat["reliability_status"], STATUS_OUTSIDE_RANGE)
        self.assertFalse(rel_cat["training_coverage"]["in_categorical_coverage"])

    def test_04_unsupported_category_and_missing_metadata_fallback(self):
        """Unsupported categories return UNSUPPORTED; missing metadata falls back gracefully."""
        rel_ram = assess_prediction_reliability("ram", {"capacity_gb": 32}, True)
        self.assertEqual(rel_ram["reliability_status"], STATUS_UNSUPPORTED)

        rel_no_meta = assess_prediction_reliability(
            "cpu",
            {"cores": 8, "threads": 16},
            True,
            profile={},
            metadata=None,
        )
        self.assertEqual(rel_no_meta["reliability_status"], STATUS_LIMITED_EVIDENCE)

    def test_05_service_predict_includes_reliability_fields(self):
        """PerformancePredictionService attaches reliability metadata without breaking score output."""
        cpu_row = {
            "category": "cpu",
            "brand": "AMD",
            "model": "Ryzen 5 7600",
            "specs_json": json.dumps({
                "cores": 6,
                "threads": 12,
                "boost_ghz": 5.1,
                "base_clock_ghz": 3.8,
                "tdp_w": 65,
                "socket": "AM5",
                "ram_type": "DDR5",
            }),
        }
        pred = self.service.predict_component(cpu_row)
        self.assertEqual(pred["status"], "available")
        self.assertTrue(pred["is_prediction"])
        self.assertEqual(pred["reliability_status"], STATUS_SUPPORTED)
        self.assertIsNotNone(pred["error_range"])
        self.assertGreater(len(pred["influential_features"]), 0)

        # Non-CPU/GPU component must return UNSUPPORTED
        psu_pred = self.service.predict_component({"category": "psu", "brand": "Corsair", "model": "RM750"})
        self.assertEqual(psu_pred["status"], "unsupported")
        self.assertEqual(psu_pred["reliability_status"], STATUS_UNSUPPORTED)
        self.assertFalse(psu_pred["is_prediction"])

    def test_06_api_ml_models_and_build_integration(self):
        """FastAPI /api/ml/models and /api/recommend/build expose reliability metadata cleanly."""
        ml_resp = self.client.get("/api/ml/models")
        self.assertEqual(ml_resp.status_code, 200)
        ml_data = ml_resp.json()
        self.assertTrue(ml_data["cpu"]["available"])
        self.assertTrue(ml_data["gpu"]["available"])
        self.assertIn("error_calibration", ml_data["cpu"]["reliability_profile"])

        build_resp = self.client.post(
            "/api/build/recommend",
            json={"usage": "Gaming", "budget": 85000},
        )
        self.assertEqual(build_resp.status_code, 200)
        nodes = build_resp.json()["nodes"]
        cpu_nodes = [n for n in nodes if n.get("data", {}).get("category") == "cpu"]
        self.assertGreater(len(cpu_nodes), 0)
        ml_pred = cpu_nodes[0]["data"].get("mlPrediction")
        self.assertIsNotNone(ml_pred)
        self.assertIn(
            ml_pred.get("reliabilityStatus"),
            {STATUS_SUPPORTED, STATUS_LIMITED_EVIDENCE, STATUS_OUTSIDE_RANGE, STATUS_UNSUPPORTED},
        )

    def test_07_secondary_shoulder_thresholds_boundaries_and_tail_protection(self):
        """Secondary low-leverage interior shoulders (>=5 tail samples) upgrade while genuine tails stay restricted."""
        from src.recommender.catalog_data import CatalogService

        # 1. Synthetic boundary verification for secondary shoulder policy
        base_profile = {
            "numeric_bounds": {
                "clock": {
                    "min": 1000.0,
                    "p025": 1100.0,
                    "p05": 1200.0,
                    "p95": 2500.0,
                    "p975": 2700.0,
                    "max": 2800.0,
                    "oof_perm_r2_drop_mean": 0.01,
                    "tail_support_count": 6,
                }
            },
            "categorical_coverage": {},
        }
        # Strictly inside (p025, p975) with low R2 drop & >=5 tail count -> SUPPORTED
        ok_res = assess_prediction_reliability("gpu", {"clock": 2650.0}, True, profile=base_profile)
        self.assertEqual(ok_res["reliability_status"], STATUS_SUPPORTED)

        # Tied right at p975 boundary (2700 == p975) -> LIMITED EVIDENCE
        tie_profile = json.loads(json.dumps(base_profile))
        tie_res = assess_prediction_reliability("gpu", {"clock": 2700.0}, True, profile=tie_profile)
        self.assertEqual(tie_res["reliability_status"], STATUS_LIMITED_EVIDENCE)

        # Max endpoint (2800 == max) -> LIMITED EVIDENCE
        max_res = assess_prediction_reliability("gpu", {"clock": 2800.0}, True, profile=tie_profile)
        self.assertEqual(max_res["reliability_status"], STATUS_LIMITED_EVIDENCE)

        # Out-of-bounds (> max) -> OUTSIDE TRAINING RANGE
        ood_res = assess_prediction_reliability("gpu", {"clock": 2850.0}, True, profile=tie_profile)
        self.assertEqual(ood_res["reliability_status"], STATUS_OUTSIDE_RANGE)

        # Fewer than 5 tail observations (< MIN_TAIL_SUPPORT_COUNT) -> LIMITED EVIDENCE
        thin_profile = json.loads(json.dumps(base_profile))
        thin_profile["numeric_bounds"]["clock"]["tail_support_count"] = 4
        thin_res = assess_prediction_reliability("gpu", {"clock": 2650.0}, True, profile=thin_profile)
        self.assertEqual(thin_res["reliability_status"], STATUS_LIMITED_EVIDENCE)

        # High-leverage primary driver (r2_drop >= 0.05) stays strictly [p05, p95] -> LIMITED EVIDENCE
        hi_profile = json.loads(json.dumps(base_profile))
        hi_profile["numeric_bounds"]["clock"]["oof_perm_r2_drop_mean"] = 0.05
        hi_res = assess_prediction_reliability("gpu", {"clock": 2650.0}, True, profile=hi_profile)
        self.assertEqual(hi_res["reliability_status"], STATUS_LIMITED_EVIDENCE)

        # 2. Catalog verification across upgraded & preserved CPU/GPU components
        cat = CatalogService.get_instance()
        df = cat.get_active_components().set_index("component_id", drop=False)

        for cid in (
            "gpu-intel-arc-b580-12gb",
            "CAND_GPU_144",
            "gpu-rx-9060-xt-16gb",
            "gpu-amd-radeon-rx-9060-xt-8gb",
            "DS3_GPU_036",
            "CAND_GPU_079",
            "CAND_GPU_005",
            "CAND_GPU_131",
            "CAND_GPU_069",
        ):
            pred = self.service.predict_component(df.loc[cid].to_dict())
            self.assertEqual(pred["reliability_status"], STATUS_SUPPORTED, cid)
            self.assertEqual(pred["coverage_warnings"], [], cid)

        for cid in (
            "gpu-nvidia-asus-rog-astral-rtx5090-o32g",
            "CAND_GPU_126",
            "CAND_GPU_038",
            "CAND_GPU_057",
            "DS3_GPU_004",
        ):
            pred = self.service.predict_component(df.loc[cid].to_dict())
            self.assertEqual(pred["reliability_status"], STATUS_LIMITED_EVIDENCE, cid)

        for cid in ("cpu-r9-9900x", "amd-ryzen-9-9900x3d", "CAND_CPU_034"):
            pred = self.service.predict_component(df.loc[cid].to_dict())
            self.assertEqual(pred["reliability_status"], STATUS_SUPPORTED, cid)

        for cid in ("CAND_CPU_043", "DS3_CPU_054", "CAND_CPU_063"):
            pred = self.service.predict_component(df.loc[cid].to_dict())
            self.assertEqual(pred["reliability_status"], STATUS_LIMITED_EVIDENCE, cid)


if __name__ == "__main__":
    unittest.main()
