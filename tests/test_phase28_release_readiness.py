"""
BuildWise-AI — Phase 28: Final Catalog Cleanup & Version 1.0 Release Readiness Tests
"""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from experiments.performance_prediction.reliability import STATUS_UNSUPPORTED
from src.api.main import app
from src.performance_service import get_performance_service
from src.recommender.catalog_data import CatalogService
from src.storage.db import get_project, init_db, list_projects, save_project
from src.validator import load_and_validate

ROOT = Path(__file__).resolve().parent.parent


class Phase28ReleaseReadinessTests(unittest.TestCase):
    """End-to-end acceptance, active catalog cleanup, integrity, and fresh-install tests."""

    @classmethod
    def setUpClass(cls) -> None:
        CatalogService._instance = None
        cls.catalog = CatalogService.get_instance()
        cls.perf = get_performance_service()
        cls.client = TestClient(app)

    def test_01_active_catalog_filtering_and_summary_counts(self) -> None:
        lifecycle = self.catalog.get_lifecycle_counts()
        self.assertEqual(lifecycle.get("ACTIVE"), 987)
        self.assertEqual(lifecycle.get("DISCONTINUED"), 0)
        self.assertEqual(lifecycle.get("UNKNOWN"), 85)
        self.assertEqual(sum(lifecycle.values()), 1072)

        active_df = self.catalog.get_active_components(include_discontinued=False)
        self.assertEqual(len(active_df), 1072)

        res_sum = self.client.get("/api/catalog/summary")
        self.assertEqual(res_sum.status_code, 200)
        summary = res_sum.json()
        self.assertEqual(summary["components_count"], 1072)
        self.assertEqual(summary["priced_components_count"], 582)
        self.assertEqual(summary["prices_count"], 612)
        self.assertEqual(summary["benchmarks_count"], 266)
        for removed_key in (
            "browsable_components_count",
            "hidden_components_count",
            "discontinued_components_count",
            "unpriced_components_count",
            "hidden_unpriced_components_count",
        ):
            self.assertNotIn(removed_key, summary)

        # Excluded DISCONTINUED products are absent from operational catalog & API browsing
        res_default = self.client.get("/api/catalog/components", params={"query": "CAND_GPU_077"})
        self.assertEqual(res_default.status_code, 200)
        self.assertEqual(res_default.json(), [])

        res_rx580 = self.client.get("/api/catalog/components", params={"query": "RX 580"})
        self.assertEqual(res_rx580.status_code, 200)
        for item in res_rx580.json():
            self.assertNotEqual(item["lifecycle_status"], "DISCONTINUED")

        # Priced UNKNOWN lifecycle components remain present and flagged rather than deleted
        unknown_id = next(
            cid
            for cid, ms in self.catalog.market_status_lookup.items()
            if ms.get("lifecycle_status") == "UNKNOWN" and self.catalog.has_valid_price(cid)
        )
        res_unk = self.client.get("/api/catalog/components", params={"query": unknown_id})
        self.assertEqual(res_unk.status_code, 200)
        self.assertEqual(len(res_unk.json()), 1)
        self.assertEqual(res_unk.json()[0]["lifecycle_status"], "UNKNOWN")

    def test_02_catalog_dataset_and_artifact_integrity(self) -> None:
        comp, prices, issues = load_and_validate(ROOT / "data")
        self.assertEqual(issues, [])
        self.assertEqual(len(comp), 1072)
        self.assertEqual(len(prices), 612)

        arch_dir = ROOT / "archive" / "catalog_excluded"
        arch_comp = pd.read_csv(arch_dir / "components_excluded.csv")
        arch_prices = pd.read_csv(arch_dir / "prices_excluded.csv")
        arch_bench = pd.read_csv(arch_dir / "benchmarks_excluded.csv")
        arch_ms = pd.read_csv(arch_dir / "component_market_status_excluded.csv")
        self.assertEqual(len(arch_comp), 136)
        self.assertEqual(len(arch_prices), 30)
        self.assertEqual(len(arch_bench), 41)
        self.assertEqual(len(arch_ms), 136)
        self.assertEqual(len(comp) + len(arch_comp), 1208)

        cids = set(comp["component_id"])
        bench = pd.read_csv(ROOT / "data" / "benchmarks.csv")
        mkt = pd.read_csv(ROOT / "data" / "component_market_status.csv")
        gpu_specs = pd.read_csv(ROOT / "data" / "ml" / "gpu_specifications_v1.csv")
        gpu_exp = pd.read_csv(ROOT / "data" / "ml" / "gpu_benchmark_expansion_v1.csv")
        cpu_tr = pd.read_csv(ROOT / "experiments" / "performance_prediction" / "data" / "cpu_training_dataset.csv")
        gpu_tr = pd.read_csv(ROOT / "experiments" / "performance_prediction" / "data" / "gpu_training_dataset.csv")

        self.assertEqual(set(prices["component_id"]) - cids, set())
        self.assertEqual(set(bench["component_id"]) - cids, set())
        self.assertEqual(set(mkt["component_id"]), cids)
        self.assertEqual(set(gpu_specs["component_id"]) - cids, set())
        self.assertEqual(set(gpu_tr["component_id"]) - (cids | set(gpu_exp["component_id"])), set())
        self.assertEqual(len(cpu_tr), 208)
        self.assertEqual(len(gpu_tr), 169)

        self.assertFalse(comp["component_id"].duplicated().any())
        self.assertFalse(prices["price_id"].duplicated().any())
        self.assertFalse(bench["benchmark_id"].duplicated().any())
        self.assertFalse(mkt["component_id"].duplicated().any())
        self.assertFalse(gpu_specs["component_id"].duplicated().any())
        self.assertEqual(len(gpu_specs), 168)

        required_files = [
            "README.md",
            "INSTALLATION.md",
            "requirements.txt",
            ".env.example",
            ".gitignore",
            "frontend/package.json",
            "frontend/package-lock.json",
            "scripts/setup_windows.ps1",
            "scripts/start_windows.ps1",
            "data/component_market_status.csv",
            "data/system_workload_benchmarks.csv",
            "data/ml/cpu_benchmark_expansion_v1.csv",
            "experiments/performance_prediction/models/best_cpu_pipeline.joblib",
            "experiments/performance_prediction/models/best_gpu_pipeline.joblib",
            "experiments/performance_prediction/models/cpu_model_metadata.json",
            "experiments/performance_prediction/models/gpu_model_metadata.json",
            "experiments/performance_prediction/models/reliability_profiles.json",
        ]
        for rel in required_files:
            self.assertTrue((ROOT / rel).exists(), f"Missing required release file: {rel}")

        with open(ROOT / "experiments" / "performance_prediction" / "models" / "cpu_model_metadata.json") as f:
            self.assertEqual(json.load(f)["selected_algorithm"], "Gradient Boosting")
        with open(ROOT / "experiments" / "performance_prediction" / "models" / "gpu_model_metadata.json") as f:
            self.assertEqual(json.load(f)["selected_algorithm"], "Ridge Regression (alpha=0.1)")

    def test_03_fresh_sqlite_auto_initialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "nested" / "fresh_buildwise.db"
            self.assertFalse(db_path.exists())
            init_db(db_path=db_path)
            self.assertTrue(db_path.exists())

            saved = save_project(
                {
                    "id": "p_fresh_test",
                    "mode": "build",
                    "name": "Fresh Windows Test Build",
                    "inputs": {"usage": "Gaming", "budget": 75000},
                    "nodes": [{"id": "n-final", "data": {"label": "Final"}}],
                    "edges": [],
                    "summary": {"total": 72000, "budget": 75000},
                },
                db_path=db_path,
            )
            self.assertEqual(saved["id"], "p_fresh_test")
            fetched = get_project("p_fresh_test", db_path=db_path)
            self.assertIsNotNone(fetched)
            self.assertEqual(fetched["summary"]["total"], 72000)
            self.assertEqual(len(list_projects(db_path=db_path)), 1)

    def test_04_build_mode_acceptance_workflows(self) -> None:
        # 1. Gaming, Productivity, General Purpose builds
        for usage, budget, expected_profile in [
            ("Gaming", 85000, "Gaming"),
            ("Productivity", 100000, "Productivity"),
            ("General Purpose", 60000, "General Purpose"),
        ]:
            res = self.client.post("/api/build/recommend", json={"usage": usage, "budget": budget})
            self.assertEqual(res.status_code, 200, f"Build failed for {usage}: {res.text}")
            proj = res.json()
            summary = proj["summary"]
            self.assertLessEqual(summary["total"], budget)
            self.assertIn(summary["status"], {"compatible", "warning"})
            self.assertNotEqual(summary.get("validationStatus"), "incompatible")
            val_checks = proj["recommendationSnapshot"]["validation"]["checks"]
            self.assertFalse(any(chk.get("status") == "incompatible" for chk in val_checks))
            self.assertEqual(summary["workloadScore"]["workload_profile"], expected_profile)

            comp_nodes = [n for n in proj["nodes"] if n["data"].get("kind") == "component"]
            self.assertGreaterEqual(len(comp_nodes), 7)
            for node in comp_nodes:
                d = node["data"]
                self.assertNotEqual(d.get("lifecycleStatus"), "DISCONTINUED")
                self.assertGreater(d.get("price", 0), 0)
                if d.get("category") in ("cpu", "gpu"):
                    self.assertIsNotNone(d.get("mlPrediction"))
                    self.assertIn("reliabilityStatus", d["mlPrediction"])

            # Verify SQLite persistence + PDF & CSV export
            pid = proj["id"]
            self.assertEqual(self.client.get(f"/api/projects/{pid}").status_code, 200)
            pdf = self.client.get(f"/api/export/{pid}/pdf")
            self.assertEqual(pdf.status_code, 200)
            self.assertTrue(pdf.content.startswith(b"%PDF-"))
            csv_res = self.client.get(f"/api/export/{pid}/csv")
            self.assertEqual(csv_res.status_code, 200)
            self.assertGreater(len(csv_res.content), 100)

        # 2. Insufficient budget rejected cleanly
        res_low = self.client.post("/api/build/recommend", json={"usage": "Gaming", "budget": 12000})
        self.assertEqual(res_low.status_code, 400)

        # 3. Component replacement (valid succeeds, discontinued rejected)
        gaming_proj = self.client.post("/api/build/recommend", json={"usage": "Gaming", "budget": 85000}).json()
        pid = gaming_proj["id"]
        gpu_node = next(n for n in gaming_proj["nodes"] if n["data"].get("category") == "gpu")
        alts = gpu_node["data"].get("alternatives", [])
        self.assertTrue(len(alts) > 0)

        swap_ok = self.client.post(
            f"/api/workflow/{pid}/replace-component",
            json={"category": "gpu", "new_component_id": alts[0]["id"]},
        )
        self.assertEqual(swap_ok.status_code, 200)
        swapped_gpu = next(n for n in swap_ok.json()["nodes"] if n["data"].get("category") == "gpu")
        self.assertEqual(swapped_gpu["data"]["componentId"], alts[0]["id"])

        swap_disc = self.client.post(
            f"/api/workflow/{pid}/replace-component",
            json={"category": "gpu", "new_component_id": "CAND_GPU_077"},
        )
        self.assertEqual(swap_disc.status_code, 400)
        self.assertIn("not found", swap_disc.json()["detail"].lower())

    def test_05_upgrade_mode_acceptance_workflows_and_unsupported_honesty(self) -> None:
        # 1. Retained discontinued CPU & GPU baseline with GPU + PSU dependency upgrade
        res = self.client.post(
            "/api/upgrade/recommend",
            json={
                "existing": {
                    "cpu": "AMD Ryzen 5 3500",
                    "gpu": "AMD Radeon RX 580 8GB",
                    "motherboard": "MSI B450 TOMAHAWK",
                    "ram": "Corsair Vengeance LPX 16GB DDR4-3200",
                    "storage": "WD Black SN850X 2TB",
                    "psu": "Corsair CV450 450W",
                },
                "budget": 45000,
                "goal": "Better Gaming Performance",
            },
        )
        self.assertEqual(res.status_code, 200)
        proj = res.json()
        pid = proj["id"]

        cpu_node = next(n for n in proj["nodes"] if n["id"] == "n-cpu")["data"]
        self.assertEqual(cpu_node["componentId"], "CAND_CPU_020")
        self.assertEqual(cpu_node["lifecycleStatus"], "DISCONTINUED")
        self.assertEqual(cpu_node["availability"], "installed")
        self.assertEqual(cpu_node["price"], 0)

        gpu_node = next(n for n in proj["nodes"] if n["id"] == "n-gpu")["data"]
        self.assertNotEqual(gpu_node["lifecycleStatus"], "DISCONTINUED")
        self.assertGreater(gpu_node["price"], 0)
        self.assertIsNotNone(proj["summary"].get("workloadComparison"))

        # Check PDF/CSV exports for upgrade project
        pdf = self.client.get(f"/api/export/{pid}/pdf")
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.content.startswith(b"%PDF-"))
        csv_res = self.client.get(f"/api/export/{pid}/csv")
        self.assertEqual(csv_res.status_code, 200)

        # Manual replacement with active alt allowed; discontinued replacement blocked
        alts = gpu_node.get("alternatives", [])
        if alts:
            rep_ok = self.client.post(
                f"/api/workflow/{pid}/replace-component",
                json={"category": "gpu", "new_component_id": alts[0]["id"]},
            )
            self.assertEqual(rep_ok.status_code, 200)

        rep_disc = self.client.post(
            f"/api/workflow/{pid}/replace-component",
            json={"category": "cpu", "new_component_id": "CAND_CPU_020"},
        )
        self.assertEqual(rep_disc.status_code, 400)

        # 2. CPU upgrade path
        cpu_up = self.client.post(
            "/api/upgrade/recommend",
            json={
                "existing": {
                    "cpu": "Ryzen 5 3600",
                    "gpu": "RTX 3060 12GB",
                    "motherboard": "MSI B450 TOMAHAWK",
                    "ram": "16GB DDR4",
                    "psu": "Corsair RM750x",
                },
                "budget": 35000,
                "goal": "Faster Productivity",
            },
        )
        self.assertEqual(cpu_up.status_code, 200)
        cpu_up_node = next(n for n in cpu_up.json()["nodes"] if n["id"] == "n-cpu")["data"]
        self.assertNotEqual(cpu_up_node["lifecycleStatus"], "DISCONTINUED")

        # 3. Excluded unenriched GPUs preserved in archive remain honestly flagged as UNSUPPORTED
        arch_by_id = {
            r["component_id"]: r.to_dict()
            for _, r in self.catalog.df_archived_components.iterrows()
        }
        for unsupported_id in ("gpu-rtx-5080-fe", "CAND_GPU_075"):
            self.assertIsNone(self.catalog.get_component(unsupported_id))
            row = arch_by_id[unsupported_id]
            pred = self.perf.predict_component(row)
            self.assertEqual(pred["status"], "unavailable")
            self.assertEqual(pred["reliability_status"], STATUS_UNSUPPORTED)


if __name__ == "__main__":
    unittest.main()
