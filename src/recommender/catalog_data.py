"""
BuildWise-AI — Catalog Data Access Layer

Loads and indexes production CSV datasets (components, prices, benchmarks)
without any Streamlit or UI dependencies for pure API and recommendation usage.
"""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger("catalog_data")

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
ARCHIVE_EXCLUDED_DIR = ROOT / "archive" / "catalog_excluded"

DEFAULT_AVAILABILITY_FRESHNESS_DAYS = 7

INDIAN_RETAILER_DOMAINS = {
    "primeabgb.com",
    "flipkart.com",
    "mdcomputers.in",
    "pcstudio.in",
    "computechstore.in",
    "vedantcomputers.com",
    "elitehubs.com",
    "theitdepot.com",
    "clarioncomputers.in",
    "tpstech.in",
    "compify.in",
    "amazon.in",
}


def parse_specs(raw_value: Any) -> Dict[str, Any]:
    """Safely decodes JSON specifications from catalog strings or dicts."""
    if isinstance(raw_value, dict):
        return raw_value
    if not raw_value or pd.isna(raw_value):
        return {}
    try:
        return json.loads(str(raw_value))
    except (json.JSONDecodeError, TypeError):
        return {}


def price_to_int(raw_value: Any) -> Optional[int]:
    """Converts price values safely to integer INR."""
    if pd.isna(raw_value) or raw_value is None or raw_value == "":
        return None
    try:
        val = float(raw_value)
        if not math.isfinite(val) or val <= 0:
            return None
        return int(round(val))
    except (ValueError, TypeError):
        return None


def observation_freshness(
    checked_at_str: Any, freshness_days: int = DEFAULT_AVAILABILITY_FRESHNESS_DAYS, now: Optional[datetime] = None
) -> Tuple[str, Optional[int]]:
    """Evaluates observation date freshness."""
    if not checked_at_str or pd.isna(checked_at_str):
        return "unknown", None
    val = str(checked_at_str).strip()
    if not val:
        return "unknown", None
    try:
        dt = datetime.fromisoformat(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        cur = now or datetime.now(timezone.utc)
        age = (cur - dt).days
        if age < 0:
            return "recent", 0
        status = "recent" if age <= freshness_days else "stale"
        return status, age
    except Exception:
        return "unknown", None


def build_prices_lookup(df_prices: pd.DataFrame, freshness_days: int = DEFAULT_AVAILABILITY_FRESHNESS_DAYS) -> Dict[str, List[Dict[str, Any]]]:
    """Builds a lookup mapping component_id -> list of price observations sorted by price."""
    lookup: Dict[str, List[Dict[str, Any]]] = {}
    now = datetime.now(timezone.utc)
    for _, row in df_prices.iterrows():
        component_id = str(row.get("component_id", "")).strip()
        if not component_id:
            continue
        price_val = price_to_int(row.get("price_inr"))
        if price_val is None:
            continue
        freshness, age_days = observation_freshness(row.get("checked_at"), freshness_days, now=now)
        entry = {
            "price_id": str(row.get("price_id", "")).strip(),
            "component_id": component_id,
            "seller": str(row.get("seller", "")).strip(),
            "price_inr": price_val,
            "source_url": str(row.get("source_url", "")).strip(),
            "checked_at": str(row.get("checked_at", "")).strip(),
            "availability": str(row.get("availability", "unknown")).strip().casefold(),
            "freshness": freshness,
            "age_days": age_days,
            "price_type": str(row.get("price_type", "seller_observation")).strip().casefold() or "seller_observation",
            "price_basis": "User-provided planning estimate" if str(row.get("price_type", "")).strip().casefold() == "planning_estimate" else "Verified retailer observation",
            "provenance": str(row.get("provenance", "")).strip(),
        }
        lookup.setdefault(component_id, []).append(entry)
    for cid in lookup:
        lookup[cid].sort(key=lambda item: item["price_inr"])
    return lookup


def build_benchmarks_lookup(df_benchmarks: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """
    Builds a lookup mapping component_id -> benchmark information.
    Supports both the normalized Phase 11+ `data/benchmarks.csv` schema
    (benchmark_suite, benchmark_metric, score, source_name, source_url, verified_date)
    and legacy wide-column fixture formats.
    """
    lookup: Dict[str, Dict[str, Any]] = {}
    for _, row in df_benchmarks.iterrows():
        cid = str(row.get("component_id", "")).strip()
        if not cid:
            continue

        entry = lookup.setdefault(
            cid,
            {
                "component_id": cid,
                "benchmark_source": "",
                "source_url": "",
                "benchmark_suite": "",
                "benchmark_metric": "",
                "cinebench_r23_single": None,
                "cinebench_r23_multi": None,
                "timespy_graphics": None,
                "recorded_at": "",
            },
        )

        # Normalize metadata columns across both schemas
        source = str(row.get("source_name") or row.get("benchmark_source") or "").strip()
        if source and source.lower() != "nan":
            entry["benchmark_source"] = source
        source_url = str(row.get("source_url") or "").strip()
        if source_url and source_url.lower() != "nan":
            entry["source_url"] = source_url
        recorded = str(row.get("verified_date") or row.get("recorded_at") or "").strip()
        if recorded and recorded.lower() != "nan":
            entry["recorded_at"] = recorded

        # Legacy wide columns if provided
        if row.get("cinebench_r23_single") is not None and not pd.isna(row.get("cinebench_r23_single")):
            entry["cinebench_r23_single"] = float(row.get("cinebench_r23_single"))
        if row.get("cinebench_r23_multi") is not None and not pd.isna(row.get("cinebench_r23_multi")):
            entry["cinebench_r23_multi"] = float(row.get("cinebench_r23_multi"))
        if row.get("timespy_graphics") is not None and not pd.isna(row.get("timespy_graphics")):
            entry["timespy_graphics"] = float(row.get("timespy_graphics"))

        # Normalized schema: map suite/metric/score
        suite = str(row.get("benchmark_suite") or "").strip()
        metric = str(row.get("benchmark_metric") or "").strip()
        raw_score = row.get("score")
        if raw_score is not None and not pd.isna(raw_score):
            try:
                score_val = float(raw_score)
            except (TypeError, ValueError):
                score_val = None
            if score_val is not None:
                suite_l = suite.casefold()
                metric_l = metric.casefold()
                if "cinebench" in suite_l:
                    if "single" in metric_l:
                        entry["cinebench_r23_single"] = score_val
                    else:
                        entry["cinebench_r23_multi"] = score_val
                elif "time spy" in suite_l or "timespy" in suite_l:
                    entry["timespy_graphics"] = score_val
                if suite:
                    entry["benchmark_suite"] = suite
                if metric:
                    entry["benchmark_metric"] = metric

    return lookup


def choose_best_price(
    component_id: str,
    prices_lookup: Dict[str, List[Dict[str, Any]]],
    prefer_available: bool = True,
    allow_planning_estimates: bool = True,
) -> Optional[Dict[str, Any]]:
    """Picks the best price entry for a component."""
    entries = prices_lookup.get(component_id, [])
    if not allow_planning_estimates:
        entries = [item for item in entries if item.get("price_type") != "planning_estimate"]
    if not entries:
        return None
    if not prefer_available:
        return min(entries, key=lambda item: (item["price_inr"], item["price_type"] == "planning_estimate"))

    def availability_priority(item: Dict[str, Any]) -> int:
        if item["price_type"] == "planning_estimate":
            return 4
        if item["availability"] == "available" and item["freshness"] == "recent":
            return 0
        if item["availability"] == "unknown" or item["freshness"] == "unknown":
            return 1
        if item["availability"] == "available":
            return 2
        return 3

    return min(entries, key=lambda item: (availability_priority(item), item["price_inr"]))


class CatalogService:
    """Singleton service to access production catalog DataFrames and lookups."""
    _instance: Optional[CatalogService] = None

    def __init__(self):
        self.components_path = DATA_DIR / "components.csv"
        self.prices_path = DATA_DIR / "prices.csv"
        self.benchmarks_path = DATA_DIR / "benchmarks.csv"
        self.market_status_path = DATA_DIR / "component_market_status.csv"

        self.df_components = pd.read_csv(self.components_path)
        self.df_prices = pd.read_csv(self.prices_path)
        self.df_benchmarks = pd.read_csv(self.benchmarks_path)

        self.prices_lookup = build_prices_lookup(self.df_prices)
        self.benchmarks_lookup = build_benchmarks_lookup(self.df_benchmarks)
        self.market_status_lookup: Dict[str, Dict[str, str]] = {}
        if self.market_status_path.exists():
            df_ms = pd.read_csv(self.market_status_path)
            for _, row in df_ms.iterrows():
                cid = str(row.get("component_id", "")).strip()
                if cid:
                    self.market_status_lookup[cid] = {
                        "lifecycle_status": str(row.get("lifecycle_status", "UNKNOWN")).strip() or "UNKNOWN",
                        "indian_market_status": str(row.get("indian_market_status", "UNKNOWN")).strip() or "UNKNOWN",
                        "evidence_source": str(row.get("evidence_source", "")).strip(),
                        "evidence_note": str(row.get("evidence_note", "")).strip(),
                        "checked_at": str(row.get("checked_at", "")).strip(),
                    }

        # Historical archived records preserved strictly for Upgrade Mode existing hardware baselines
        arch_comp_path = ARCHIVE_EXCLUDED_DIR / "components_excluded.csv"
        self.df_archived_components = (
            pd.read_csv(arch_comp_path) if arch_comp_path.is_file() else pd.DataFrame(columns=self.df_components.columns)
        )
        arch_bench_path = ARCHIVE_EXCLUDED_DIR / "benchmarks_excluded.csv"
        self.archived_benchmarks_lookup = (
            build_benchmarks_lookup(pd.read_csv(arch_bench_path)) if arch_bench_path.is_file() else {}
        )
        self.archived_market_status_lookup: Dict[str, Dict[str, str]] = {}
        arch_ms_path = ARCHIVE_EXCLUDED_DIR / "component_market_status_excluded.csv"
        if arch_ms_path.is_file():
            for _, row in pd.read_csv(arch_ms_path).iterrows():
                cid = str(row.get("component_id", "")).strip()
                if cid:
                    self.archived_market_status_lookup[cid] = {
                        "lifecycle_status": str(row.get("lifecycle_status", "UNKNOWN")).strip() or "UNKNOWN",
                        "indian_market_status": str(row.get("indian_market_status", "UNKNOWN")).strip() or "UNKNOWN",
                        "evidence_source": str(row.get("evidence_source", "")).strip(),
                        "evidence_note": str(row.get("evidence_note", "")).strip(),
                        "checked_at": str(row.get("checked_at", "")).strip(),
                    }
        logger.info(
            "CatalogService loaded: %d components (%d archived baselines), %d prices, %d benchmarks, %d market statuses",
            len(self.df_components), len(self.df_archived_components), len(self.df_prices), len(self.df_benchmarks), len(self.market_status_lookup)
        )

    def get_market_status(self, component_id: str) -> Dict[str, str]:
        lookup = getattr(self, "market_status_lookup", {})
        if component_id in lookup:
            return lookup[component_id]
        arch_lookup = getattr(self, "archived_market_status_lookup", {})
        if component_id in arch_lookup:
            return arch_lookup[component_id]
        return {
            "lifecycle_status": "UNKNOWN",
            "indian_market_status": "UNKNOWN",
            "evidence_source": "",
            "evidence_note": "No market-status record available.",
            "checked_at": "",
        }

    def get_benchmark(self, component_id: str) -> Optional[Dict[str, Any]]:
        """Returns benchmark record from operational benchmarks or archived historical baselines."""
        return self.benchmarks_lookup.get(component_id) or getattr(
            self, "archived_benchmarks_lookup", {}
        ).get(component_id)

    def get_upgrade_baseline_catalog_df(self) -> pd.DataFrame:
        """Returns operational + archived historical components for Upgrade Mode existing hardware lookup."""
        arch = getattr(self, "df_archived_components", pd.DataFrame())
        if arch.empty:
            return self.df_components
        return pd.concat([self.df_components, arch], ignore_index=True).drop_duplicates(
            subset=["component_id"], keep="first"
        )

    def is_discontinued(self, component_id: str) -> bool:
        """Returns True if the component has lifecycle_status == 'DISCONTINUED'."""
        return self.get_market_status(component_id).get("lifecycle_status") == "DISCONTINUED"

    def has_valid_price(self, component_id: str, allow_planning_estimates: bool = True) -> bool:
        """
        Returns True if the component has at least one valid positive INR price observation,
        regardless of whether its recorded availability is available, unavailable, or unknown.
        """
        entries = self.prices_lookup.get(str(component_id).strip(), [])
        if not allow_planning_estimates:
            entries = [e for e in entries if e.get("price_type") != "planning_estimate"]
        return bool(entries)

    def get_unpriced_component_ids(self) -> set[str]:
        """Dynamically computes distinct component IDs lacking valid INR price observations."""
        all_ids = set(self.df_components["component_id"].astype(str).str.strip())
        priced_ids = {cid for cid, entries in self.prices_lookup.items() if entries}
        return all_ids - priced_ids

    def get_active_components(self, include_discontinued: bool = False) -> pd.DataFrame:
        """
        Returns catalog components excluding DISCONTINUED records by default.
        Preserves ACTIVE and UNKNOWN lifecycle components while leaving historical
        DataFrames untouched for Upgrade Mode and saved-project lookups.
        """
        if include_discontinued:
            return self.df_components
        active_mask = ~self.df_components["component_id"].astype(str).map(self.is_discontinued)
        return self.df_components[active_mask]

    def get_browsable_components(
        self,
        include_discontinued: bool = False,
        include_unpriced: bool = False,
    ) -> pd.DataFrame:
        """
        Returns catalog components eligible for default browsing and new purchases.
        Excludes DISCONTINUED components (unless include_discontinued=True) and components
        without a valid INR price observation (unless include_unpriced=True).
        """
        df = self.get_active_components(include_discontinued=include_discontinued)
        if include_unpriced:
            return df
        priced_mask = df["component_id"].astype(str).map(self.has_valid_price)
        return df[priced_mask]

    def get_lifecycle_counts(self) -> Dict[str, int]:
        """Returns catalog counts grouped by lifecycle_status."""
        counts = {"ACTIVE": 0, "DISCONTINUED": 0, "UNKNOWN": 0}
        for cid in self.df_components["component_id"].astype(str):
            status = self.get_market_status(cid).get("lifecycle_status", "UNKNOWN")
            counts[status] = counts.get(status, 0) + 1
        return counts

    @classmethod
    def get_instance(cls) -> CatalogService:
        if cls._instance is None:
            cls._instance = CatalogService()
        return cls._instance

    def get_component(self, component_id: str) -> Optional[Dict[str, Any]]:
        rows = self.df_components[self.df_components["component_id"] == component_id]
        if rows.empty:
            return None
        return rows.iloc[0].to_dict()

    def get_components_by_category(
        self,
        category: str,
        include_discontinued: bool = True,
        include_unpriced: bool = True,
    ) -> List[Dict[str, Any]]:
        frame = self.get_browsable_components(
            include_discontinued=include_discontinued,
            include_unpriced=include_unpriced,
        )
        sub = frame[frame["category"].str.casefold() == category.casefold()]
        return sub.to_dict(orient="records")
