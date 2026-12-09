"""
BuildWise-AI — Phase 23: Price-Aware Budget Allocation & Recommendation Optimization Tests
"""
import copy
import unittest

from experiments.performance_prediction.phase18_workload_benchmarking import (
    evaluate_exhaustive_vs_bounded_on_controlled,
)
from src.performance_service import get_performance_service
from src.recommender.catalog_data import CatalogService
from src.recommender.staged_recommender import (
    generate_build_recommendation,
    generate_upgrade_recommendation,
)
from tests.test_phase18_workload_validation import _build_controlled_catalog


class Phase23BudgetOptimizationTests(unittest.TestCase):
    """Tests for Phase 23 price-aware & compatibility-aware budget optimization."""

    @classmethod
    def setUpClass(cls):
        CatalogService._instance = None
        cls.catalog = CatalogService.get_instance()
        cls.perf = get_performance_service()
        cls.ctrl = _build_controlled_catalog()

    def test_01_controlled_catalog_zero_recommendation_regret(self):
        ref = evaluate_exhaustive_vs_bounded_on_controlled(self.ctrl, budget=80000)
        for wf, row in ref.items():
            self.assertTrue(row["budget_compliant"], f"{wf} exceeded budget")
            self.assertEqual(row["recommendation_regret"], 0.0, f"{wf} had non-zero regret: {row}")

    def test_02_hard_budget_compliance_across_workloads_and_tiers(self):
        for usage in ["Gaming", "Productivity", "General Purpose"]:
            for budget in [45000, 80000, 120000, 180000]:
                res = generate_build_recommendation(usage, budget, catalog=self.catalog, perf_service=self.perf)
                self.assertFalse(res.get("error", False), f"Error for {usage} @ {budget}: {res.get('message')}")
                total = res["summary"]["total"]
                self.assertLessEqual(total, budget, f"{usage} @ {budget} exceeded budget: {total}")
                self.assertEqual(res["summary"]["remaining"], budget - total)
                self.assertIn("supportingReserve", res["summary"])
                self.assertIn("budgetUtilizationPct", res["summary"])

    def test_03_complete_supporting_components_and_market_eligibility(self):
        res = generate_build_recommendation("Gaming", 80000, catalog=self.catalog, perf_service=self.perf)
        comps = res["components"]
        for req_cat in ["cpu", "motherboard", "ram", "gpu", "storage", "psu", "case"]:
            self.assertIn(req_cat, comps, f"Missing {req_cat}")
            self.assertNotEqual(comps[req_cat]["lifecycleStatus"], "DISCONTINUED")
            self.assertEqual(comps[req_cat]["indianMarketStatus"], "VERIFIED_INDIAN_LISTING")
        # Compatibility must not be incompatible
        self.assertNotEqual(res["validation"]["status"], "incompatible")

    def test_04_price_change_affects_selection_without_changing_ml_score(self):
        ctrl_mod = copy.deepcopy(self.ctrl)
        # Artificially raise C_GPU_HIGH price above feasible budget
        ctrl_mod.prices_lookup["C_GPU_HIGH"][0]["price_inr"] = 70000
        res = generate_build_recommendation("Gaming", 80000, catalog=ctrl_mod, perf_service=self.perf)
        self.assertNotEqual(res["components"]["gpu"]["component_id"], "C_GPU_HIGH")
        self.assertLessEqual(res["summary"]["total"], 80000)

    def test_05_insufficient_budget_rejected_cleanly(self):
        res = generate_build_recommendation("Gaming", 12000, catalog=self.catalog, perf_service=self.perf)
        self.assertTrue(res.get("error"))
        self.assertEqual(res["summary"]["status"], "insufficient_budget")
        self.assertEqual(res["summary"]["minimumBuildCost"], 30030)

    def test_07_sub_30k_budgets_boundaries_and_empty_catalog_safety(self):
        from fastapi.testclient import TestClient
        from src.api.main import app

        client = TestClient(app)

        # General Purpose minimum compatible build is Rs.20,040 (no discrete GPU required below 45k)
        gp_low = client.post("/api/build/recommend", json={"usage": "General Purpose", "budget": 20000})
        self.assertEqual(gp_low.status_code, 400)
        gp_body = gp_low.json()
        self.assertEqual(gp_body["status"], "insufficient_budget")
        self.assertEqual(gp_body["minimumBuildCost"], 20040)

        for budget in (20040, 25000, 28000, 29999, 30000, 35000):
            r = client.post("/api/build/recommend", json={"usage": "General Purpose", "budget": budget})
            self.assertEqual(r.status_code, 200, f"General Purpose Rs.{budget} failed: {r.text}")
            data = r.json()
            self.assertLessEqual(data["summary"]["total"], budget)
            self.assertEqual(
                data["summary"]["total"],
                sum(c["price"] for c in data["recommendationSnapshot"]["components"].values()),
            )
            self.assertNotEqual(data["summary"]["validationStatus"], "incompatible")

        # Gaming & Productivity minimum compatible discrete-GPU build is Rs.30,030
        for usage in ("Gaming", "Productivity"):
            for budget in (15000, 20000, 25000, 28000, 29999, 30000):
                r = client.post("/api/build/recommend", json={"usage": usage, "budget": budget})
                self.assertEqual(r.status_code, 400, f"{usage} Rs.{budget} should be insufficient_budget")
                body = r.json()
                self.assertEqual(body["status"], "insufficient_budget")
                self.assertEqual(body["minimumBuildCost"], 30030)
                self.assertIn("30,030", body["detail"])

            for budget in (30030, 35000, 40000):
                r = client.post("/api/build/recommend", json={"usage": usage, "budget": budget})
                self.assertEqual(r.status_code, 200, f"{usage} Rs.{budget} failed: {r.text}")
                data = r.json()
                self.assertLessEqual(data["summary"]["total"], budget)
                self.assertEqual(
                    data["summary"]["total"],
                    sum(c["price"] for c in data["recommendationSnapshot"]["components"].values()),
                )
                self.assertNotEqual(data["summary"]["validationStatus"], "incompatible")

        # Empty candidate pool must return structured insufficient_budget instead of crashing
        for empty_cat in ("gpu", "cpu", "psu"):
            cat_empty = copy.deepcopy(self.catalog)
            cat_empty.df_components = cat_empty.df_components[cat_empty.df_components["category"] != empty_cat]
            err_res = generate_build_recommendation("Gaming", 45000, catalog=cat_empty, perf_service=self.perf)
            self.assertTrue(err_res.get("error"))
            self.assertEqual(err_res["summary"]["status"], "insufficient_budget")
            self.assertEqual(err_res["nodes"], [])

    def test_06_upgrade_mode_dependency_and_retained_preserved(self):
        existing = {
            "cpu": "AMD Ryzen 5 5600X",
            "motherboard": "MSI B550M PRO-VDH WIFI",
            "ram": "Corsair Vengeance LPX 16GB DDR4-3200",
            "gpu": "NVIDIA GeForce GTX 1660 Super",
            "storage": "WD Blue SN570 500GB",
            "psu": "Corsair CV450 450W",
            "case": "NZXT H5 Flow",
            "cooler": "DeepCool AK400",
        }
        res = generate_upgrade_recommendation(existing, 75000, "Better Gaming Performance", catalog=self.catalog, perf_service=self.perf)
        roles = res["summary"]["upgradeRoles"]
        self.assertEqual(roles.get("gpu"), "primary")
        self.assertIn("retained", roles.values())
        self.assertLessEqual(res["summary"]["total"], 75000)
        for cat, role in roles.items():
            if role == "retained":
                node = next(n for n in res["nodes"] if n["id"] == f"n-{cat}")["data"]
                self.assertEqual(node["price"], 0)
                self.assertEqual(node["availability"], "installed")


if __name__ == "__main__":
    unittest.main()
