"""
BuildWise-AI — Complete Indian PC Component Price Enrichment Tests
"""
import copy
import json
import unittest
from pathlib import Path

import pandas as pd

from src.performance_service import get_performance_service
from experiments.price_research.complete_enrichment_import import run_complete_enrichment
from src.validator import load_and_validate


class CompletePriceEnrichmentTests(unittest.TestCase):
    """Tests for complete Indian PC component price enrichment."""

    @classmethod
    def setUpClass(cls):
        cls.comp_df, cls.prices_df, cls.issues = load_and_validate("data")
        cls.perf = get_performance_service()

    def test_01_all_40_imported_observations_valid(self):
        self.assertEqual(self.issues, [])
        self.assertEqual(len(self.comp_df), 1072)
        self.assertEqual(len(self.prices_df), 612)

        expected_ids = {f"PRICE_{i}" for i in range(1123, 1163)}
        arch_prices_df = pd.read_csv(Path("archive/catalog_excluded/prices_excluded.csv"))
        combined_prices = pd.concat([self.prices_df, arch_prices_df], ignore_index=True)
        imported = combined_prices[combined_prices["price_id"].isin(expected_ids)]
        self.assertEqual(len(imported), 40)
        for _, row in imported.iterrows():
            self.assertGreater(int(row["price_inr"]), 0)
            self.assertTrue(str(row["source_url"]).startswith("https://"))
            self.assertEqual(str(row["checked_at"]), "2026-11-27")
            self.assertEqual(str(row["price_type"]), "seller_observation")

    def test_02_legacy_price_type_backfill_and_planning_estimate_preserved(self):
        missing_pt = self.prices_df["price_type"].isna().sum()
        self.assertEqual(int(missing_pt), 0)

        pe = self.prices_df[self.prices_df["price_id"] == "price-psu-rm750x-2024-planning-estimate-01"].iloc[0]
        self.assertEqual(pe["price_type"], "planning_estimate")
        self.assertEqual(pe["availability"], "unknown")

    def test_03_duplicate_prevention_on_reimport(self):
        dry = run_complete_enrichment(dry_run=True)
        self.assertEqual(dry["imported_count"], 0)
        self.assertEqual(len(dry["skipped_duplicates"]), 40)

    def test_04_manifest_and_coverage_metrics(self):
        manifest_path = Path("experiments/price_research/complete_price_research_manifest.csv")
        self.assertTrue(manifest_path.exists())
        mdf = pd.read_csv(manifest_path)
        self.assertEqual(len(mdf), 145)
        counts = mdf["resolution_status"].value_counts().to_dict()
        self.assertEqual(counts.get("imported"), 38)
        self.assertEqual(counts.get("discontinued_legacy"), 93)
        self.assertEqual(counts.get("no_verified_listing_india"), 13)
        self.assertEqual(counts.get("pending_verification"), 1)

        unique_priced = self.prices_df["component_id"].astype(str).nunique()
        self.assertEqual(unique_priced, 582)
        self.assertAlmostEqual(unique_priced / len(self.comp_df) * 100.0, 54.29, places=2)

    def test_05_price_ml_separation(self):
        cpu_a = {
            "category": "cpu", "brand": "AMD", "model": "Ryzen 9 9950X3D2 Dual Edition", "price_inr": 92989,
            "specs_json": json.dumps({"cores": 16, "threads": 32, "boost_ghz": 5.7, "base_clock_ghz": 4.3, "tdp_w": 170, "socket": "AM5", "ram_type": "DDR5"}),
        }
        cpu_b = copy.deepcopy(cpu_a)
        cpu_b["price_inr"] = 120000
        self.assertEqual(self.perf.predict_cpu(cpu_a)["score"], self.perf.predict_cpu(cpu_b)["score"])


if __name__ == "__main__":
    unittest.main()
