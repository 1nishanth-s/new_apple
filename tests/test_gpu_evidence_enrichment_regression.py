"""Regression tests for GPU benchmark evidence enrichment and reliability improvements."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from experiments.performance_prediction.reliability import (
    STATUS_LIMITED_EVIDENCE,
    STATUS_OUTSIDE_RANGE,
    STATUS_SUPPORTED,
    load_reliability_profiles,
)
from experiments.performance_prediction.service import get_performance_service
from src.api.main import app

ROOT = Path(__file__).resolve().parents[1]


class GpuEvidenceEnrichmentRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.comps = pd.read_csv(ROOT / "data" / "components.csv")
        cls.gpus = cls.comps[cls.comps["category"] == "gpu"].set_index("component_id", drop=False)
        cls.bench = pd.read_csv(ROOT / "data" / "benchmarks.csv")
        cls.gpu_train = pd.read_csv(
            ROOT / "experiments" / "performance_prediction" / "data" / "gpu_training_dataset.csv"
        )
        cls.meta = json.loads(
            (ROOT / "experiments" / "performance_prediction" / "models" / "gpu_model_metadata.json").read_text(
                encoding="utf-8"
            )
        )
        cls.profiles = load_reliability_profiles()
        cls.perf = get_performance_service()
        cls.client = TestClient(app)

    def test_01_dataset_size_uniqueness_and_architecture_representation(self) -> None:
        gpu_bm = self.bench[self.bench["category"] == "gpu"]
        self.assertEqual(len(gpu_bm), 127)
        self.assertEqual(len(self.gpu_train), 169)
        self.assertFalse(gpu_bm["component_id"].duplicated().any())
        self.assertFalse(gpu_bm["benchmark_id"].duplicated().any())
        self.assertTrue((gpu_bm["benchmark_suite"] == "3DMark Time Spy").all())
        self.assertTrue((gpu_bm["benchmark_metric"] == "Graphics Score").all())

        arch_cov = self.profiles["gpu"]["categorical_coverage"]["architecture"]
        for arch, cnt in arch_cov.items():
            self.assertGreaterEqual(cnt, 5, f"Architecture {arch} below minimum support threshold")
        mem_cov = self.profiles["gpu"]["categorical_coverage"]["memory_type"]
        for mtype, cnt in mem_cov.items():
            self.assertGreaterEqual(cnt, 5, f"Memory type {mtype} below minimum support threshold")

    def test_02_xe_hpg_arc_a750_and_b580_reliability_upgrades(self) -> None:
        for cid in (
            "CAND_GPU_070",
            "CAND_GPU_071",
            "CAND_GPU_072",
            "CAND_GPU_073",
            "CAND_GPU_123",
            "CAND_GPU_124",
            "CAND_GPU_125",
        ):
            res = self.perf.predict_gpu(self.gpus.loc[cid].to_dict())
            self.assertEqual(res["status"], "available")
            self.assertEqual(res["reliability_status"], STATUS_SUPPORTED, cid)
            self.assertEqual(res["coverage_warnings"], [], cid)

        # ASRock Arc B580 Steel Legend (base_clock_mhz=2800 max endpoint) stays LIMITED EVIDENCE; standard 2670 MHz B580 is SUPPORTED
        b580_oc = self.perf.predict_gpu(self.gpus.loc["CAND_GPU_126"].to_dict())
        self.assertEqual(b580_oc["status"], "available")
        self.assertEqual(b580_oc["reliability_status"], STATUS_LIMITED_EVIDENCE)
        self.assertFalse(any("sparse" in w.lower() for w in b580_oc["coverage_warnings"]))
        self.assertEqual(self.perf.predict_gpu(self.gpus.loc["CAND_GPU_144"].to_dict())["reliability_status"], STATUS_SUPPORTED)

    def test_03_honest_500w_tail_and_flagship_preservation(self) -> None:
        # 500W RTX 4090 OC models stay SUPPORTED via exact 5% empirical quantile mass (9/169 = 5.33% >= 5%)
        for cid in ("DS3_GPU_036", "CAND_GPU_079"):
            res = self.perf.predict_gpu(self.gpus.loc[cid].to_dict())
            self.assertEqual(res["reliability_status"], STATUS_SUPPORTED)
            self.assertEqual(res["coverage_warnings"], [])

        # Newly enriched entry-level GPUs backed by verified ComputerBase / Notebookcheck scores upgrade cleanly
        for cid in ("CAND_GPU_005", "CAND_GPU_131", "CAND_GPU_069"):
            res = self.perf.predict_gpu(self.gpus.loc[cid].to_dict())
            self.assertEqual(res["reliability_status"], STATUS_SUPPORTED, cid)
            self.assertEqual(res["coverage_warnings"], [], cid)

        # RTX 5090 flagship remains genuinely flagged at its 575W / 1792 GB/s / 512-bit / 32GB tail
        astral = self.perf.predict_gpu(self.gpus.loc["gpu-nvidia-asus-rog-astral-rtx5090-o32g"].to_dict())
        self.assertEqual(astral["reliability_status"], STATUS_LIMITED_EVIDENCE)
        self.assertTrue(any("board_power_w" in w and "575" in w for w in astral["coverage_warnings"]))

        windforce = self.perf.predict_gpu(self.gpus.loc["CAND_GPU_095"].to_dict())
        self.assertEqual(windforce["reliability_status"], STATUS_SUPPORTED)

        # Remaining 14 genuine tail / unbenchmarked / extreme GPUs stay LIMITED EVIDENCE
        remaining_limited = {
            "gpu-nvidia-asus-rog-astral-rtx5090-o32g",
            "CAND_GPU_126",
            "CAND_GPU_038",
            "CAND_GPU_039",
            "CAND_GPU_066",
            "CAND_GPU_067",
            "DS3_GPU_004",
            "DS3_GPU_022",
            "CAND_GPU_001",
            "CAND_GPU_041",
            "CAND_GPU_057",
            "CAND_GPU_058",
            "CAND_GPU_068",
            "CAND_GPU_074",
        }

        counts = {"SUPPORTED": 0, "LIMITED EVIDENCE": 0, "OUTSIDE TRAINING RANGE": 0}
        actual_limited = set()
        for cid, row in self.gpus.iterrows():
            st = self.perf.predict_gpu(row.to_dict())["reliability_status"]
            counts[st] = counts.get(st, 0) + 1
            if st == STATUS_LIMITED_EVIDENCE:
                actual_limited.add(cid)
        self.assertEqual(counts[STATUS_SUPPORTED], 154)
        self.assertEqual(counts[STATUS_LIMITED_EVIDENCE], 14)
        self.assertEqual(actual_limited, remaining_limited)
        self.assertEqual(counts[STATUS_OUTSIDE_RANGE], 0)
        self.assertEqual(self.perf.predict_gpu(self.gpus.loc["CAND_GPU_036"].to_dict())["reliability_status"], STATUS_SUPPORTED)

    def test_04_model_uses_ridge_with_engineered_interactions(self) -> None:
        self.assertEqual(self.meta["selected_algorithm"], "Ridge Regression (alpha=0.1)")
        self.assertEqual(
            self.meta["features"].get("engineered_features"),
            ["bw_power_geom", "clock_power_prod", "log_bandwidth", "power_per_gb", "clock_power_sqrt", "log_power"],
        )
        self.assertGreater(self.meta["metrics"]["cv"]["r2_mean"], 0.95)
        self.assertGreater(self.meta["metrics"]["holdout"]["r2"], 0.92)

    def test_05_gaming_build_mode_and_upgrade_mode_end_to_end(self) -> None:
        r40 = self.client.post("/api/build/recommend", json={"usage": "Gaming", "budget": 40000})
        self.assertEqual(r40.status_code, 200)
        gpu_40 = r40.json()["recommendationSnapshot"]["components"]["gpu"]
        self.assertIn("Arc A750", gpu_40["model"])
        self.assertEqual(gpu_40["mlPrediction"]["reliabilityStatus"], STATUS_SUPPORTED)
        self.assertEqual(gpu_40["mlPrediction"]["coverageWarnings"], [])

        for budget in (60000, 80000):
            resp = self.client.post("/api/build/recommend", json={"usage": "Gaming", "budget": budget})
            self.assertEqual(resp.status_code, 200)
            proj = resp.json()
            self.assertLessEqual(proj["summary"]["total"], budget)
            self.assertNotEqual(proj["summary"]["status"], "incompatible")

        up = self.client.post(
            "/api/upgrade/recommend",
            json={
                "existing": {
                    "cpu": "AMD Ryzen 5 3600",
                    "gpu": "NVIDIA GeForce GTX 1660 Super",
                    "motherboard": "MSI B450 TOMAHAWK",
                    "ram": "Corsair Vengeance LPX 16GB DDR4-3200",
                    "psu": "Corsair CV450 450W",
                },
                "budget": 40000,
                "goal": "Better Gaming Performance",
            },
        )
        self.assertEqual(up.status_code, 200)


if __name__ == "__main__":
    unittest.main()
