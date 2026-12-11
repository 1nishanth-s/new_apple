"""Regression tests for Upgrade Mode DDR4/DDR5 motherboard-authoritative RAM compatibility."""
from __future__ import annotations

import copy
import unittest

from fastapi.testclient import TestClient

from src.api.main import app
from src.compatibility import check_cpu_motherboard_ram, check_motherboard_ram
from src.recommender.catalog_data import CatalogService
from src.recommender.evaluator import evaluate_component_compatibility
from src.recommender.staged_recommender import (
    _find_compatible_dependency_candidate,
    generate_upgrade_recommendation,
    replace_component_in_workflow,
)
from src.storage.db import init_db


class UpgradeRamCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = CatalogService.get_instance()
        cls.client = TestClient(app)
        init_db()

    @staticmethod
    def _ram_node(api_response: dict) -> dict:
        return next(n for n in api_response["nodes"] if n["data"].get("category") == "ram")

    def test_01_ddr4_and_ddr5_pairwise_and_normalized_metadata(self):
        """Motherboard + RAM checks enforce single DDR generation and normalize case/whitespace."""
        ddr4_mb = {"ram_type": " ddr4 "}
        ddr5_mb = {"ram_type": "DDR5"}
        ddr4_ram = {"ram_type": "DDR4"}
        ddr5_ram = {"ram_type": " ddr5 "}

        self.assertEqual(check_motherboard_ram(ddr4_mb, ddr4_ram).status, "compatible")
        self.assertEqual(check_motherboard_ram(ddr4_mb, ddr5_ram).status, "incompatible")
        self.assertEqual(check_motherboard_ram(ddr5_mb, ddr5_ram).status, "compatible")
        self.assertEqual(check_motherboard_ram(ddr5_mb, ddr4_ram).status, "incompatible")

    def test_02_dual_ddr4_ddr5_cpu_respects_authoritative_motherboard(self):
        """A DDR4/DDR5 CPU never overrides a DDR4 or DDR5 motherboard's physical RAM standard."""
        dual_cpu = {"socket": "LGA1700", "ram_type": "DDR4/DDR5"}
        ddr4_mb = {"socket": "LGA1700", "ram_type": "DDR4"}
        ddr5_mb = {"socket": "LGA1700", "ram_type": "DDR5"}
        ddr4_ram = {"ram_type": "DDR4"}
        ddr5_ram = {"ram_type": "DDR5"}

        self.assertEqual(check_cpu_motherboard_ram(dual_cpu, ddr4_mb, ddr4_ram).status, "compatible")
        self.assertEqual(check_cpu_motherboard_ram(dual_cpu, ddr4_mb, ddr5_ram).status, "incompatible")
        self.assertEqual(check_cpu_motherboard_ram(dual_cpu, ddr5_mb, ddr5_ram).status, "compatible")
        self.assertEqual(check_cpu_motherboard_ram(dual_cpu, ddr5_mb, ddr4_ram).status, "incompatible")

        # Evaluator also enforces motherboard authority when CPU supports both DDR4/DDR5
        eval_ddr4_ctx = {
            "cpu": {"category": "cpu", "specs": dual_cpu},
            "motherboard": {"category": "motherboard", "specs": ddr4_mb},
        }
        self.assertEqual(
            evaluate_component_compatibility({"category": "ram", "specs": ddr5_ram}, eval_ddr4_ctx)["status"],
            "incompatible",
        )

    def test_03_missing_and_ambiguous_specs_return_unknown_not_compatible(self):
        """Missing or ambiguous motherboard RAM generation must evaluate to 'unknown', never 'compatible'."""
        dual_cpu = {"socket": "LGA1700", "ram_type": "DDR4/DDR5"}
        ddr5_ram = {"ram_type": "DDR5"}

        # Missing motherboard ram_type
        self.assertEqual(check_motherboard_ram({}, ddr5_ram).status, "unknown")
        self.assertEqual(check_cpu_motherboard_ram(dual_cpu, {"socket": "LGA1700"}, ddr5_ram).status, "unknown")

        # Ambiguous motherboard ram_type (physical motherboard cannot accept both)
        ambiguous_mb = {"socket": "LGA1700", "ram_type": "DDR4/DDR5"}
        self.assertEqual(check_motherboard_ram(ambiguous_mb, ddr5_ram).status, "unknown")
        self.assertEqual(check_cpu_motherboard_ram(dual_cpu, ambiguous_mb, ddr5_ram).status, "unknown")

        # Placeholder value treated as unknown
        self.assertEqual(check_motherboard_ram({"ram_type": "Unknown"}, ddr5_ram).status, "unknown")

        # Upgrade Mode end-to-end with unlisted motherboard lacking DDR spec
        res = generate_upgrade_recommendation(
            existing_hardware={
                "cpu": "Intel Core i5-13600K",
                "motherboard": "Custom Unlisted ATX Board",
                "ram": "16GB",
                "gpu": "RTX 3060",
                "psu": "650W",
            },
            budget_inr=15000,
            goal="Upgrade RAM",
            catalog=self.catalog,
        )
        self.assertEqual(res["summary"]["status"], "unknown")
        self.assertNotEqual(res["summary"]["status"], "compatible")
        self.assertNotIn("ram", res["summary"]["upgradedCategories"])
        notes_text = " ".join(res["summary"].get("notes", [])).casefold()
        self.assertIn("missing or ambiguous", notes_text)

    def test_04_upgrade_api_dual_cpu_with_ddr4_motherboard_selects_ddr4_only(self):
        """/api/upgrade/recommend with 13600K (DDR4/DDR5) + DDR4 motherboard must pick DDR4 only."""
        payload = {
            "existing": {
                "cpu": "Intel Core i5-13600K",
                "motherboard": "MSI PRO B660M-A DDR4",
                "ram": "Corsair Vengeance LPX 8GB DDR4",
                "gpu": "RTX 3060",
                "psu": "650W",
            },
            "budget": 15000,
            "goal": "Upgrade RAM",
        }
        response = self.client.post("/api/upgrade/recommend", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["summary"]["status"], "compatible")
        self.assertIn("ram", data["summary"]["upgradedCategories"])

        ram_node = self._ram_node(data)
        self.assertEqual(ram_node["data"]["specs"].get("ram_type"), "DDR4")
        for alt in ram_node["data"].get("alternatives", []):
            self.assertEqual(alt["specs"].get("ram_type"), "DDR4")

    def test_05_upgrade_api_dual_cpu_with_ddr5_motherboard_selects_ddr5_only(self):
        """/api/upgrade/recommend with 13600K (DDR4/DDR5) + DDR5 motherboard must pick DDR5 only."""
        payload = {
            "existing": {
                "cpu": "Intel Core i5-13600K",
                "motherboard": "MSI PRO Z790-A WIFI",
                "ram": "8GB DDR5",
                "gpu": "RTX 3060",
                "psu": "650W",
            },
            "budget": 15000,
            "goal": "Upgrade RAM",
        }
        response = self.client.post("/api/upgrade/recommend", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["summary"]["status"], "compatible")
        self.assertIn("ram", data["summary"]["upgradedCategories"])

        ram_node = self._ram_node(data)
        self.assertEqual(ram_node["data"]["specs"].get("ram_type"), "DDR5")
        for alt in ram_node["data"].get("alternatives", []):
            self.assertEqual(alt["specs"].get("ram_type"), "DDR5")

    def test_06_low_budget_ddr5_upgrade_never_falls_back_to_ddr4(self):
        """Low RAM upgrade budget on a DDR5 board must never fall back to cheap DDR4 RAM."""
        for mb_name, cpu_name in [
            ("MSI PRO Z790-A WIFI", "Intel Core i5-13600K"),
            ("MSI B650 Tomahawk WiFi", "AMD Ryzen 5 7600"),
        ]:
            res = self.client.post(
                "/api/upgrade/recommend",
                json={
                    "existing": {
                        "cpu": cpu_name,
                        "motherboard": mb_name,
                        "ram": "16GB DDR5",
                        "gpu": "RTX 3060",
                        "psu": "650W",
                    },
                    "budget": 2500,
                    "goal": "Upgrade RAM",
                },
            )
            self.assertEqual(res.status_code, 200)
            data = res.json()
            ram_node = self._ram_node(data)
            self.assertNotEqual(ram_node["data"]["specs"].get("ram_type"), "DDR4")
            self.assertIn("ram", data["summary"]["unresolvedCategories"])
            self.assertEqual(data["summary"]["status"], "incompatible")
            self.assertLessEqual(data["summary"]["total"], 2500)

    def test_07_no_compatible_ram_candidates_returns_structured_result(self):
        """When the catalog contains zero matching RAM kits, return structured unresolved result without errors."""
        no_ddr5_ram_catalog = copy.copy(self.catalog)
        df = self.catalog.df_components
        # Keep everything except DDR5 RAM kits
        no_ddr5_ram_catalog.df_components = df[
            ~((df["category"].str.casefold() == "ram") & (df["specs_json"].str.contains("DDR5", case=False, na=False)))
        ].copy()

        res = generate_upgrade_recommendation(
            existing_hardware={
                "cpu": "AMD Ryzen 5 7600",
                "motherboard": "MSI B650 Tomahawk WiFi",
                "ram": "16GB DDR5",
                "gpu": "RTX 3060",
                "psu": "650W",
            },
            budget_inr=20000,
            goal="Upgrade RAM",
            catalog=no_ddr5_ram_catalog,
        )
        self.assertEqual(res["summary"]["status"], "incompatible")
        self.assertTrue(res["summary"].get("noCompatibleUpgrade"))
        self.assertIn("ram", res["summary"]["unresolvedCategories"])
        self.assertNotEqual(res["proposed"]["ram"]["specs"].get("ram_type"), "DDR4")

        # Dependency candidate helper also returns None rather than DDR4
        dep = _find_compatible_dependency_candidate(
            "ram",
            {
                "cpu": {"category": "cpu", "specs": {"socket": "AM5", "ram_type": "DDR5"}},
                "motherboard": {"category": "motherboard", "specs": {"socket": "AM5", "ram_type": "DDR5"}},
            },
            no_ddr5_ram_catalog,
        )
        self.assertIsNone(dep)

    def test_08_workflow_replace_motherboard_resolves_compatible_ram_generation(self):
        """Replacing motherboard to DDR5 in Upgrade Mode replaces retained DDR4 RAM with DDR5."""
        initial = self.client.post(
            "/api/upgrade/recommend",
            json={
                "existing": {
                    "cpu": "Intel Core i5-13600K",
                    "motherboard": "MSI PRO B660M-A DDR4",
                    "ram": "Corsair Vengeance LPX 16GB DDR4",
                    "gpu": "RTX 3060",
                    "psu": "Cooler Master MWE 650 Bronze",
                },
                "budget": 30000,
                "goal": "Upgrade RAM",
            },
        )
        self.assertEqual(initial.status_code, 200)
        proj = initial.json()
        snap = proj["recommendationSnapshot"]
        # Pick a valid priced DDR5 LGA1700 motherboard from catalog
        ddr5_lga1700_mb = next(
            c
            for _, c in self.catalog.df_components.iterrows()
            if c["category"] == "motherboard"
            and "LGA1700" in str(c["specs_json"])
            and '"DDR5"' in str(c["specs_json"])
            and self.catalog.has_valid_price(c["component_id"])
            and self.catalog.get_market_status(c["component_id"]).get("lifecycle_status") != "DISCONTINUED"
        )
        workflow_state = {
            "mode": "upgrade",
            "inputs": proj["inputs"],
            "existing": snap["existing"],
            "deltas": snap.get("deltas", {}),
            "summary": snap["summary"],
            "components": snap["proposed"],
        }
        updated = replace_component_in_workflow(
            workflow_state,
            "motherboard",
            ddr5_lga1700_mb["component_id"],
            catalog=self.catalog,
        )
        self.assertEqual(updated["components"]["motherboard"]["specs"].get("ram_type"), "DDR5")
        self.assertEqual(updated["components"]["ram"]["specs"].get("ram_type"), "DDR5")
        self.assertNotEqual(updated["summary"]["status"], "incompatible")


if __name__ == "__main__":
    unittest.main()
