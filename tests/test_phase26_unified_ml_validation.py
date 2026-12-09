"""
BuildWise-AI — Phase 26: Unified ML Calibration & Full-System Integration Validation Tests
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from experiments.performance_prediction import config
from experiments.performance_prediction.explainability import evaluate_group_cv_and_holdout
from experiments.performance_prediction.inference import (
    CPU_MODEL_PATH,
    GPU_MODEL_PATH,
    load_cpu_metadata,
    load_cpu_model,
    load_gpu_metadata,
    load_gpu_model,
)
from experiments.performance_prediction.reliability import (
    STATUS_LIMITED_EVIDENCE,
    STATUS_OUTSIDE_RANGE,
    STATUS_SUPPORTED,
    STATUS_UNSUPPORTED,
    load_reliability_profiles,
)
from experiments.performance_prediction.train import (
    build_cpu_engineered_preprocessing_pipeline,
    build_gpu_engineered_preprocessing_pipeline,
)
from src.api.main import app
from src.export.csv_exporter import generate_build_csv, generate_upgrade_csv
from src.export.pdf_exporter import generate_build_pdf, generate_upgrade_pdf
from src.performance_service import get_performance_service
from src.recommender.catalog_data import CatalogService
from src.recommender.staged_recommender import (
    generate_build_recommendation,
    generate_upgrade_recommendation,
    replace_component_in_workflow,
)
from src.recommender.workload_scoring import (
    NORMALIZATION_HISTORY,
    NORMALIZATION_VERSION,
    WORKLOAD_PROFILES,
    compute_overall_workload_score,
    get_normalization_reference,
    normalize_benchmark_score,
)
from src.storage.db import get_project, init_db, save_project

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Phase26UnifiedValidationTests(unittest.TestCase):
    """End-to-end calibration, revalidation, normalization, and stack integration checks."""

    @classmethod
    def setUpClass(cls):
        cls.catalog = CatalogService.get_instance()
        cls.perf = get_performance_service()
        cls.client = TestClient(app)
        cls.cpu_meta = load_cpu_metadata()
        cls.gpu_meta = load_gpu_metadata()
        cls.profiles = load_reliability_profiles()

    def test_01_production_artifacts_metadata_and_service_sync(self):
        """Production pipelines, datasets, and service metadata labels match promoted Phases 24 & 25 models."""
        self.assertEqual(_sha256(CPU_MODEL_PATH), self.cpu_meta["artifacts"]["pipeline_sha256"])
        self.assertEqual(_sha256(config.CPU_TRAINING_CSV), self.cpu_meta["dataset"]["sha256"])
        self.assertEqual(_sha256(GPU_MODEL_PATH), self.gpu_meta["artifacts"]["pipeline_sha256"])
        self.assertEqual(_sha256(config.GPU_TRAINING_CSV), self.gpu_meta["dataset"]["sha256"])

        self.assertEqual(self.cpu_meta["selected_algorithm"], "Gradient Boosting")
        self.assertEqual(self.cpu_meta["dataset"]["sample_count"], 208)
        self.assertEqual(self.cpu_meta["dataset"]["group_count"], 11)
        self.assertEqual(self.gpu_meta["selected_algorithm"], "Ridge Regression (alpha=0.1)")
        self.assertEqual(self.gpu_meta["dataset"]["sample_count"], 160)
        self.assertEqual(self.gpu_meta["dataset"]["group_count"], 45)

        # Service layer dynamically reports current models & training contexts
        cpu_row = self.catalog.df_components[self.catalog.df_components["category"] == "cpu"].iloc[0].to_dict()
        gpu_row = self.catalog.df_components[self.catalog.df_components["component_id"] == "DS3_GPU_001"].iloc[0].to_dict()
        cpu_pred = self.perf.predict_cpu(cpu_row)
        gpu_pred = self.perf.predict_gpu(gpu_row)

        self.assertEqual(cpu_pred["model_name"], "Gradient Boosting")
        self.assertIn("208 empirical observations", cpu_pred["training_context"])
        self.assertEqual(gpu_pred["model_name"], "Ridge Regression (alpha=0.1)")
        self.assertIn("160 empirical observations", gpu_pred["training_context"])

    def test_02_leakage_safe_group_cv_and_unseen_category_revalidation(self):
        """Revalidates CPU & GPU models against DummyRegressor and unseen categorical values."""
        cpu_df = pd.read_csv(config.CPU_TRAINING_CSV)
        gpu_df = pd.read_csv(config.GPU_TRAINING_CSV)

        cpu_eval = evaluate_group_cv_and_holdout(
            cpu_df,
            config.CPU_NUMERIC_FEATURES,
            config.CPU_CATEGORICAL_FEATURES,
            config.CPU_TARGET,
            "group_id",
            alpha=25.0,
            n_splits=5,
            preprocessor_builder=build_cpu_engineered_preprocessing_pipeline,
        )
        self.assertGreater(cpu_eval["ridge_cv"]["r2_mean"], 0.90)
        self.assertGreater(cpu_eval["ridge_holdout"]["r2"], 0.95)
        self.assertLess(cpu_eval["ridge_cv"]["mae_mean"], cpu_eval["dummy_cv"]["mae_mean"])

        gpu_eval = evaluate_group_cv_and_holdout(
            gpu_df,
            config.GPU_NUMERIC_FEATURES,
            config.GPU_CATEGORICAL_FEATURES,
            config.GPU_TARGET,
            "group_id",
            alpha=0.5,
            n_splits=4,
            preprocessor_builder=build_gpu_engineered_preprocessing_pipeline,
        )
        self.assertGreater(gpu_eval["ridge_cv"]["r2_mean"], 0.85)
        self.assertGreater(gpu_eval["ridge_holdout"]["r2"], 0.90)
        self.assertLess(gpu_eval["ridge_cv"]["mae_mean"], gpu_eval["dummy_cv"]["mae_mean"])

        # Unseen category degrades cleanly to handle_unknown='ignore' + OUTSIDE TRAINING RANGE
        cpu_unseen = {
            "category": "cpu",
            "brand": "UnknownMaker",
            "model": "FutureChip",
            "specs_json": json.dumps({
                "cores": 8, "threads": 16, "boost_ghz": 5.0, "base_clock_ghz": 3.8,
                "tdp_w": 105, "socket": "LGA9999", "ram_type": "DDR6",
            }),
        }
        res_unseen = self.perf.predict_cpu(cpu_unseen)
        self.assertEqual(res_unseen["status"], "available")
        self.assertEqual(res_unseen["reliability_status"], STATUS_OUTSIDE_RANGE)
        self.assertFalse(res_unseen["training_coverage"]["in_categorical_coverage"])

    def test_03_versioned_normalization_and_historical_interpretability(self):
        """Verifies v1.1 recalibration and preserved v1.0 historical bounds remain reproducible."""
        self.assertEqual(NORMALIZATION_VERSION, "v1.1-p05-p95-clipped")
        self.assertIn("v1.0-p05-p95-clipped", NORMALIZATION_HISTORY)
        self.assertIn("v1.1-p05-p95-clipped", NORMALIZATION_HISTORY)

        v10_gpu = get_normalization_reference("gpu", version="v1.0-p05-p95-clipped")
        v11_gpu = get_normalization_reference("gpu", version="v1.1-p05-p95-clipped")
        self.assertEqual(v10_gpu["p05"], 7764.0)
        self.assertEqual(v11_gpu["p05"], 3541.8)

        # Entry-level GPU (~5,000 Time Spy Graphics) no longer collapses to 0.0 under v1.1
        self.assertEqual(normalize_benchmark_score(5000.0, "gpu", version="v1.0-p05-p95-clipped"), 0.0)
        self.assertGreater(normalize_benchmark_score(5000.0, "gpu", version="v1.1-p05-p95-clipped"), 0.0)

        # Workload weights unchanged
        self.assertEqual(WORKLOAD_PROFILES["Gaming"].gpu_weight, 0.70)
        self.assertEqual(WORKLOAD_PROFILES["Productivity"].cpu_weight, 0.70)
        self.assertEqual(WORKLOAD_PROFILES["General Purpose"].cpu_weight, 0.50)

        # Missing/unsupported never coerce to zero
        inc = compute_overall_workload_score(
            {"status": "available", "score": 20000.0, "reliability_status": STATUS_SUPPORTED},
            {"status": "unavailable", "score": None, "reliability_status": STATUS_UNSUPPORTED},
            "Gaming",
        )
        self.assertIsNone(inc["overall_performance_score"])
        self.assertEqual(inc["scoring_status"], "incomplete")

    def test_04_full_catalog_inference_coverage_audit(self):
        """Audits inference across all 1,072 production components ensuring strict bounds and no silent crashes."""
        df = self.catalog.df_components
        cpu_rows = df[df["category"].str.casefold() == "cpu"]
        gpu_rows = df[df["category"].str.casefold() == "gpu"]
        other_rows = df[~df["category"].str.casefold().isin(["cpu", "gpu"])]

        cpu_ok = cpu_unavail = 0
        for _, r in cpu_rows.iterrows():
            res = self.perf.predict_component(r.to_dict())
            self.assertNotEqual(res["status"], "error")
            if res["status"] == "available":
                self.assertGreater(res["score"], 0.0)
                cpu_ok += 1
            else:
                self.assertEqual(res["reliability_status"], STATUS_OUTSIDE_RANGE)
                cpu_unavail += 1
        self.assertEqual(len(cpu_rows), 139)
        self.assertEqual(cpu_ok + cpu_unavail, len(cpu_rows))
        self.assertEqual(cpu_ok, 139)

        gpu_ok = gpu_unavail = 0
        for _, r in gpu_rows.iterrows():
            res = self.perf.predict_component(r.to_dict())
            self.assertNotEqual(res["status"], "error")
            if res["status"] == "available":
                self.assertGreater(res["score"], 0.0)
                self.assertIn(
                    res["reliability_status"],
                    {"SUPPORTED", "LIMITED EVIDENCE", STATUS_OUTSIDE_RANGE},
                )
                gpu_ok += 1
            else:
                self.assertEqual(res["reliability_status"], STATUS_UNSUPPORTED)
                gpu_unavail += 1
        self.assertEqual(gpu_ok, 168)
        self.assertEqual(gpu_unavail, 0)

        for _, r in other_rows.head(20).iterrows():
            res = self.perf.predict_component(r.to_dict())
            self.assertEqual(res["status"], "unsupported")
            self.assertEqual(res["reliability_status"], STATUS_UNSUPPORTED)
            self.assertIsNone(res["score"])

    def test_05_empirical_benchmark_lookup_api_upgrade_replacement_and_exports(self):
        """Verifies normalized benchmarks.csv lookup, Upgrade delta recomputation, and CSV/PDF consistency."""
        # Normalized operational + archived benchmarks.csv lookup recovers all 307 entries (266 + 41)
        self.assertEqual(len(self.catalog.benchmarks_lookup), 266)
        self.assertEqual(
            len(self.catalog.benchmarks_lookup) + len(self.catalog.archived_benchmarks_lookup),
            307,
        )

        # Build Mode surfaces both empiricalBenchmark and updated ML prediction
        build_resp = self.client.post("/api/build/recommend", json={"usage": "Gaming", "budget": 80000})
        self.assertEqual(build_resp.status_code, 200)
        b_proj = build_resp.json()
        comps = b_proj["recommendationSnapshot"]["components"]
        self.assertIsNotNone(comps["cpu"].get("empiricalBenchmark"))
        self.assertIsNotNone(comps["gpu"].get("empiricalBenchmark"))
        self.assertEqual(comps["cpu"]["mlPrediction"]["model"], "Gradient Boosting")
        self.assertEqual(comps["gpu"]["mlPrediction"]["model"], "Ridge Regression (alpha=0.1)")

        # Build Exports preserve both empirical & ML predictions
        b_csv = generate_build_csv(b_proj)
        self.assertIn("Gradient Boosting", b_csv)
        self.assertIn("Ridge Regression (alpha=0.1)", b_csv)
        self.assertIn(NORMALIZATION_VERSION, b_csv)
        b_pdf = generate_build_pdf(b_proj)
        self.assertTrue(b_pdf.startswith(b"%PDF-"))

        # Upgrade Mode deltas export cleanly & manual replacement recomputes deltas
        up_resp = self.client.post(
            "/api/upgrade/recommend",
            json={
                "existing": {
                    "cpu": "AMD Ryzen 5 3600",
                    "gpu": "MSI GeForce RTX 3050 6GB VENTUS 2X OC 6GB",
                    "motherboard": "MSI B450 TOMAHAWK MAX",
                    "ram": "Corsair Vengeance LPX 16GB",
                    "psu": "Corsair CV450 450W",
                    "storage": "Kingston A400 480GB",
                    "case": "DeepCool CC560 V2",
                    "cooler": "AMD Wraith Stealth",
                },
                "budget": 45000,
                "goal": "Better Gaming Performance",
            },
        )
        self.assertEqual(up_resp.status_code, 200)
        up_proj = up_resp.json()
        gpu_delta = up_proj["summary"]["deltas"]["gpu"]
        up_csv = generate_upgrade_csv(up_proj)
        self.assertIn(f"Baseline: {gpu_delta['baselineScore']}", up_csv)
        self.assertIn(f"Upgraded: {gpu_delta['upgradeScore']}", up_csv)
        up_pdf = generate_upgrade_pdf(up_proj)
        self.assertTrue(up_pdf.startswith(b"%PDF-"))

        # Manual GPU swap in Upgrade Mode updates deltas dynamically
        gpu_node = next(n for n in up_proj["nodes"] if n.get("data", {}).get("category") == "gpu")
        alt_id = gpu_node["data"]["alternatives"][0]["id"]
        rep_resp = self.client.post(
            f"/api/workflow/{up_proj['id']}/replace-component",
            json={"category": "gpu", "new_component_id": alt_id},
        )
        self.assertEqual(rep_resp.status_code, 200)
        rep_proj = rep_resp.json()
        self.assertIn("gpu", rep_proj["summary"]["deltas"])
        self.assertNotEqual(rep_proj["summary"]["deltas"]["gpu"]["upgradeScore"], gpu_delta["upgradeScore"])


if __name__ == "__main__":
    unittest.main()
