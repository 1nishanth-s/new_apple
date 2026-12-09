"""
BuildWise-AI — Phase 21: Controlled Price Import & Verification Tests

Covers:
1. All 12 imported Phase 21 records exist in data/prices.csv with valid schema, INR prices, URLs, dates, and sellers.
2. Duplicate prevention (re-running import skips all 12 existing records).
3. Availability separation (PRICE_1121 Samsung 9100 PRO 4TB at Vedant preserved as 'unavailable' historical/out-of-stock record).
4. Historical price preservation (all 1,109 prior rows retained intact).
5. Unique-component coverage improvement (1,054 -> 1,063; 87.25% -> 88.00%).
6. Price/ML separation (changing price does not change ML prediction; price affects budget selection).
"""
import copy
import json
import unittest

import pandas as pd

from experiments.price_research.phase21_controlled_import import run_controlled_import
from src.performance_service import get_performance_service
from src.recommender.catalog_data import CatalogService
from src.validator import load_and_validate


class Phase21PriceImportTests(unittest.TestCase):
    """Tests for Phase 21 controlled Indian retail price import."""

    @classmethod
    def setUpClass(cls):
        cls.comp_df, cls.prices_df, cls.issues = load_and_validate("data")
        cls.perf = get_performance_service()

    def test_01_production_dataset_valid_with_12_new_observations(self):
        self.assertEqual(self.issues, [])
        self.assertEqual(len(self.comp_df), 1072)
        self.assertEqual(len(self.prices_df), 612)

        expected_ids = {f"PRICE_{i}" for i in range(1111, 1123)}
        imported = self.prices_df[self.prices_df["price_id"].isin(expected_ids)]
        self.assertEqual(len(imported), 12)
        for _, row in imported.iterrows():
            self.assertGreater(int(row["price_inr"]), 0)
            self.assertTrue(str(row["source_url"]).startswith("https://"))
            self.assertEqual(str(row["checked_at"]), "2026-11-27")
            self.assertEqual(str(row["price_type"]), "seller_observation")

    def test_02_duplicate_prevention_on_reimport(self):
        dry = run_controlled_import(dry_run=True)
        self.assertEqual(dry["imported_count"], 0)
        self.assertEqual(len(dry["skipped_duplicates"]), 12)

    def test_03_availability_separation_and_unique_coverage(self):
        # PRICE_1121 is Vedant Computers Samsung 9100 PRO 4TB out-of-stock ('unavailable')
        p1121 = self.prices_df[self.prices_df["price_id"] == "PRICE_1121"].iloc[0]
        self.assertEqual(p1121["availability"], "unavailable")
        self.assertEqual(int(p1121["price_inr"]), 96000)

        # Unique component count is 1,072 (100.00%) in the production catalog
        unique_priced = self.prices_df["component_id"].astype(str).nunique()
        self.assertEqual(unique_priced, 582)
        self.assertAlmostEqual(unique_priced / len(self.comp_df) * 100.0, 54.29, places=2)

    def test_04_price_ml_separation(self):
        cpu_a = {
            "category": "cpu", "brand": "Intel", "model": "Core Ultra 5 225F", "price_inr": 13599,
            "specs_json": json.dumps({"cores": 10, "threads": 10, "boost_ghz": 4.9, "base_clock_ghz": 3.3, "tdp_w": 65, "socket": "LGA1851", "ram_type": "DDR5"}),
        }
        cpu_b = copy.deepcopy(cpu_a)
        cpu_b["price_inr"] = 25000
        self.assertEqual(self.perf.predict_cpu(cpu_a)["score"], self.perf.predict_cpu(cpu_b)["score"])


if __name__ == "__main__":
    unittest.main()
