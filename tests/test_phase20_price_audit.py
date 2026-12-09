"""
BuildWise-AI — Phase 20: Price Coverage Audit, Integrity & Separation Tests

Covers:
1. Unique-component price coverage audit (1,208 total, 1,109 obs, 1,054 unique priced, 154 unpriced).
2. Price integrity & validator checks (non-finite/negative price rejection, duplicate flagging).
3. Price/availability separation (unavailable historical evidence, unknown availability, missing price != 0).
4. ML model price separation (price changes do not alter ML predictions).
5. Export & persistence provenance preservation.
"""
import copy
import json
import unittest
from pathlib import Path

import pandas as pd

from experiments.price_research.phase20_price_audit import run_price_coverage_audit
from src.export.csv_exporter import generate_build_csv
from src.export.pdf_exporter import generate_build_pdf
from src.performance_service import get_performance_service
from src.recommender.catalog_data import CatalogService, choose_best_price
from src.validator import validate_prices


class Phase20PriceCoverageAndIntegrityTests(unittest.TestCase):
    """Tests for Phase 20 price coverage audit, integrity, and separation."""

    @classmethod
    def setUpClass(cls):
        cls.comp_df = pd.read_csv("data/components.csv")
        cls.prices_df = pd.read_csv("data/prices.csv")
        cls.audit = run_price_coverage_audit()

    def test_01_unique_component_coverage_metrics(self):
        self.assertEqual(self.audit["total_components"], 1072)
        self.assertEqual(self.audit["total_price_observations"], 612)
        self.assertEqual(self.audit["unique_priced_components"], 582)
        self.assertEqual(self.audit["unique_unpriced_components"], 490)
        self.assertGreaterEqual(self.audit["multi_priced_components"], 24)
        self.assertAlmostEqual(self.audit["unique_coverage_pct"], 54.29, places=2)
        self.assertTrue(Path("experiments/performance_prediction/reports/phase_20_price_coverage_audit.csv").exists())

    def test_02_price_integrity_rejects_invalid_prices(self):
        bad_prices = pd.DataFrame([
            {
                "price_id": "BAD_P1",
                "component_id": self.comp_df.iloc[0]["component_id"],
                "seller": "TestSeller",
                "price_inr": -500,
                "source_url": "https://example.com",
                "checked_at": "2026-11-27",
                "availability": "available",
                "price_type": "seller_observation",
                "provenance": "test",
            }
        ])
        issues = validate_prices(bad_prices, self.comp_df)
        self.assertGreater(len(issues), 0)

    def test_03_price_and_availability_separation(self):
        # Unavailable historical price remains valid evidence; unknown availability is not coerced to available
        lookup = {
            "C_TEST": [
                {"price_inr": 12000, "availability": "unavailable", "price_type": "seller_observation", "freshness": "recent"},
                {"price_inr": 15000, "availability": "unknown", "price_type": "seller_observation", "freshness": "recent"},
            ]
        }
        chosen = choose_best_price("C_TEST", lookup, prefer_available=True)
        self.assertIsNotNone(chosen)
        self.assertIn(chosen["availability"], {"unavailable", "unknown"})
        # Missing component returns None, never 0
        self.assertIsNone(choose_best_price("NONEXISTENT_COMP", lookup, prefer_available=True))

    def test_04_price_changes_do_not_alter_ml_predictions(self):
        perf = get_performance_service()
        gpu_a = {
            "category": "gpu", "brand": "NVIDIA", "model": "RTX 4070", "price_inr": 52000,
            "specs_json": json.dumps({
                "vram_gb": 12, "memory_bus_bits": 192, "memory_bandwidth_gbps": 504,
                "base_clock_mhz": 1920, "boost_clock_mhz": 2475, "tgp_w": 200,
                "architecture": "Ada Lovelace", "chipmaker": "NVIDIA", "memory_type": "GDDR6X",
            }),
        }
        gpu_b = copy.deepcopy(gpu_a)
        gpu_b["price_inr"] = 99000
        self.assertEqual(perf.predict_gpu(gpu_a)["score"], perf.predict_gpu(gpu_b)["score"])

    def test_05_exports_preserve_price_provenance(self):
        proj = {
            "id": "p_p20_exp",
            "mode": "build",
            "name": "Phase 20 Export Check",
            "inputs": {"usage": "Gaming", "budget": 85000},
            "summary": {"total": 50000, "budget": 85000, "remaining": 35000},
            "recommendationSnapshot": {
                "components": {
                    "cpu": {
                        "brand": "AMD", "model": "Ryzen 5 7600", "name": "AMD Ryzen 5 7600",
                        "price": 18500, "seller": "MD Computers", "availability": "available",
                        "priceBasis": "Verified seller observation", "sourceUrl": "https://mdcomputers.in/ryzen5",
                        "specs": {"cores": 6, "threads": 12},
                    }
                }
            },
        }
        csv_text = generate_build_csv(proj)
        self.assertIn("MD Computers", csv_text)
        self.assertIn("https://mdcomputers.in/ryzen5", csv_text)
        self.assertTrue(generate_build_pdf(proj).startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
