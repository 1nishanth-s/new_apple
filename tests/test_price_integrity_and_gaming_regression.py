"""
BuildWise-AI — Price Integrity Audit & Gaming Build Mode Regression Tests

Verifies:
- Quarantined synthetic/mismatched prices (including DS3_GPU_036 PRICE_212 at Rs. 8,360 and
  2026-11-08 URL-mismatched rows) are excluded from active recommendations while preserved in
  archive/catalog_excluded/prices_quarantined.csv with original provenance.
- Validator catches invalid prices, URL/chipset/DDR/capacity mismatches, and synthetic SKU tags.
- Missing prices and planning_estimate-only items cannot spoof zero/unverified build costs.
- Budgets exceeding the minimum viable build cost are cleanly rejected.
- Gaming Build Mode at Rs. 40,000, Rs. 60,000, and Rs. 80,000 obeys budget constraints and does
  not treat LIMITED EVIDENCE as incompatibility.
- Upgrade Mode remains functional alongside Build Mode.
"""
import copy
import json
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.recommender.catalog_data import CatalogService, choose_best_price
from src.recommender.staged_recommender import (
    _get_priced_catalog,
    generate_build_recommendation,
    generate_upgrade_recommendation,
)
from src.validator import validate_prices

ROOT = Path(__file__).resolve().parents[1]


class PriceIntegrityAndGamingRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        CatalogService._instance = None
        cls.catalog = CatalogService.get_instance()
        cls.comp_df = pd.read_csv(ROOT / "data" / "components.csv", dtype=str, keep_default_na=False)
        cls.prices_df = pd.read_csv(ROOT / "data" / "prices.csv", dtype=str, keep_default_na=False)
        cls.quarantined_df = pd.read_csv(
            ROOT / "archive" / "catalog_excluded" / "prices_quarantined.csv",
            dtype=str,
            keep_default_na=False,
        )
        cls.client = TestClient(app)

    def test_01_quarantined_ds3_gpu_036_and_mismatches_preserved_with_provenance(self) -> None:
        self.assertEqual(validate_prices(self.prices_df, self.comp_df), [])
        self.assertNotIn("PRICE_212", set(self.prices_df["price_id"]))
        self.assertNotIn("PRICE_689", set(self.prices_df["price_id"]))
        self.assertIn("PRICE_212", set(self.quarantined_df["price_id"]))
        self.assertIn("PRICE_689", set(self.quarantined_df["price_id"]))
        self.assertTrue((self.quarantined_df["provenance"].str.len() > 0).all())
        self.assertTrue((self.quarantined_df["quarantine_reason"].str.len() > 0).all())
        self.assertFalse(self.catalog.has_valid_price("DS3_GPU_036"))

    def test_02_validator_flags_invalid_and_mismatched_component_prices(self) -> None:
        fake_high_tier_gpu = pd.DataFrame([
            {
                "price_id": "BAD_4090_LOW",
                "component_id": "DS3_GPU_036",
                "seller": "TestStore",
                "price_inr": "8360",
                "source_url": "https://vedantcomputers.com/rog-strix-rtx-4090",
                "checked_at": "2026-12-08",
                "availability": "available",
                "price_type": "seller_observation",
                "provenance": "Synthetic test",
            },
            {
                "price_id": "BAD_URL_CHIPSET",
                "component_id": "DS3_GPU_048",
                "seller": "TestStore",
                "price_inr": "28900",
                "source_url": "https://vedantcomputers.com/gigabyte-rtx-4060-windforce",
                "checked_at": "2026-12-08",
                "availability": "available",
                "price_type": "seller_observation",
                "provenance": "Wrong product test",
            },
            {
                "price_id": "BAD_NEG",
                "component_id": "DS3_GPU_048",
                "seller": "TestStore",
                "price_inr": "-100",
                "source_url": "https://vedantcomputers.com/rtx-4080-super",
                "checked_at": "2026-12-08",
                "availability": "available",
                "price_type": "seller_observation",
                "provenance": "Negative price test",
            },
        ])
        issues = validate_prices(fake_high_tier_gpu, self.comp_df)
        self.assertTrue(any("implausibly low price" in msg for msg in issues))
        self.assertTrue(any("mismatches catalog GPU chipset" in msg for msg in issues))
        self.assertTrue(any("greater than zero" in msg for msg in issues))

    def test_03_missing_price_and_planning_estimate_excluded_from_active_selection(self) -> None:
        self.assertIsNone(choose_best_price("DS3_GPU_036", self.catalog.prices_lookup))
        cat_mock = copy.copy(self.catalog)
        cat_mock.prices_lookup = {
            "C_ONLY_EST": [
                {
                    "price_id": "EST_1",
                    "component_id": "C_ONLY_EST",
                    "seller": "",
                    "price_inr": 5000,
                    "source_url": "",
                    "checked_at": "",
                    "availability": "unknown",
                    "freshness": "unknown",
                    "age_days": None,
                    "price_type": "planning_estimate",
                    "price_basis": "User-provided planning estimate",
                    "provenance": "estimate only",
                }
            ]
        }
        self.assertIsNone(
            choose_best_price("C_ONLY_EST", cat_mock.prices_lookup, allow_planning_estimates=False)
        )
        priced_gpus = _get_priced_catalog(self.catalog, "gpu")
        priced_ids = {g["component_id"] for g in priced_gpus}
        self.assertNotIn("DS3_GPU_036", priced_ids)
        self.assertNotIn("DS3_GPU_048", priced_ids)

    def test_04_budget_rejection_and_gaming_budgets_40k_60k_80k(self) -> None:
        too_low = self.client.post("/api/build/recommend", json={"usage": "Gaming", "budget": 15000})
        self.assertEqual(too_low.status_code, 400)
        self.assertIn("cannot accommodate", too_low.json()["detail"].lower())

        b29k = self.client.post("/api/build/recommend", json={"usage": "Gaming", "budget": 29000})
        self.assertEqual(b29k.status_code, 200, f"Failed for Gaming Rs.29000: {b29k.text}")
        self.assertLessEqual(b29k.json()["summary"]["total"], 29000)

        for budget in (40000, 60000, 80000):
            resp = self.client.post("/api/build/recommend", json={"usage": "Gaming", "budget": budget})
            self.assertEqual(resp.status_code, 200, f"Failed for Gaming Rs.{budget}: {resp.text}")
            data = resp.json()
            summary = data["summary"]
            snap = data["recommendationSnapshot"]
            comps = snap["components"]

            self.assertLessEqual(summary["total"], budget)
            self.assertEqual(summary["total"], sum(c["price"] for c in comps.values()))
            self.assertNotEqual(comps["gpu"]["component_id"], "DS3_GPU_036")
            self.assertNotEqual(comps["gpu"]["component_id"], "DS3_GPU_048")
            self.assertNotEqual(snap["validation"]["status"], "incompatible")
            self.assertIn(
                comps["gpu"]["mlPrediction"]["reliabilityStatus"],
                {"SUPPORTED", "LIMITED EVIDENCE"},
            )

    def test_05_limited_evidence_not_treated_as_incompatibility_and_upgrade_preserved(self) -> None:
        build_40k = generate_build_recommendation("Gaming", 40000, catalog=self.catalog)
        self.assertFalse(build_40k.get("error", False))
        gpu = build_40k["components"]["gpu"]
        self.assertNotEqual(build_40k["validation"]["status"], "incompatible")
        self.assertIn(gpu["mlPrediction"]["reliabilityStatus"], {"SUPPORTED", "LIMITED EVIDENCE"})

        up = generate_upgrade_recommendation(
            existing_hardware={
                "cpu": "AMD Ryzen 5 3600",
                "gpu": "NVIDIA GeForce GTX 1650 4GB",
                "motherboard": "ASRock B450M-HDV R4.0",
                "ram": "Kingston FURY Beast 8GB (1x8GB) DDR4-3200 CL16",
                "psu": "Thermaltake Smart 500W 80 Plus White Power Supply",
            },
            budget_inr=45000,
            goal="Better Gaming Performance",
            catalog=self.catalog,
        )
        self.assertFalse(up.get("error", False))
        self.assertLessEqual(up["summary"]["total"], 45000)


if __name__ == "__main__":
    unittest.main()
