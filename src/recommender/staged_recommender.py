"""
BuildWise-AI — Staged Bounded Deterministic Recommender Engine

Generates intelligent PC build and upgrade recommendations using:
- Real catalog components from data/components.csv
- Real Indian INR prices from data/prices.csv
- Empirical benchmarks from data/benchmarks.csv
- Supervised ML performance predictions from best_cpu_pipeline & best_gpu_pipeline
- Deterministic compatibility validation from src.compatibility
- React Flow workflow graph construction (nodes & edges)
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from src.compatibility import _ram_generation_tokens, check_cpu_motherboard_ram, check_motherboard_ram
from src.performance_service import get_performance_service
from src.recommender.catalog_data import CatalogService, choose_best_price, parse_specs
from src.recommender.evaluator import evaluate_component_compatibility, validate_full_build
from src.recommender.workload_scoring import (
    NORMALIZATION_VERSION,
    compute_overall_workload_score,
    compute_upgrade_workload_comparison,
    normalize_benchmark_score,
    resolve_workload_profile,
)

logger = logging.getLogger("staged_recommender")

USAGE_PROFILES = {
    "gaming": {
        "label": "Gaming",
        "description": "High frame rates, fast GPU rendering, responsive gaming performance",
        "weights": {
            "gpu": 0.38,
            "cpu": 0.20,
            "motherboard": 0.12,
            "ram": 0.08,
            "storage": 0.07,
            "psu": 0.07,
            "case": 0.05,
            "cooler": 0.03,
        },
        "requires_gpu": True,
    },
    "programming": {
        "label": "Programming / Workstation",
        "description": "Fast compilation, multi-core CPU capacity, ample memory for containers and VMs",
        "weights": {
            "cpu": 0.32,
            "ram": 0.16,
            "motherboard": 0.13,
            "gpu": 0.18,
            "storage": 0.09,
            "psu": 0.06,
            "case": 0.04,
            "cooler": 0.02,
        },
        "requires_gpu": False,
    },
    "video editing": {
        "label": "Video Editing / Content Creation",
        "description": "4K/8K timeline playback, hardware encoding, multi-threaded CPU and high VRAM GPU",
        "weights": {
            "cpu": 0.28,
            "gpu": 0.28,
            "ram": 0.14,
            "motherboard": 0.11,
            "storage": 0.08,
            "psu": 0.06,
            "case": 0.05,
        },
        "requires_gpu": True,
    },
    "3d rendering": {
        "label": "3D Rendering / Animation",
        "description": "Blender, Maya, Cinema4D rendering with maximum GPU compute and CPU rendering capability",
        "weights": {
            "gpu": 0.35,
            "cpu": 0.25,
            "ram": 0.14,
            "motherboard": 0.11,
            "storage": 0.07,
            "psu": 0.05,
            "case": 0.03,
        },
        "requires_gpu": True,
    },
    "machine learning": {
        "label": "Machine Learning",
        "description": "CUDA tensor acceleration, high VRAM GPU capacity, and high-memory workstation layout",
        "weights": {
            "gpu": 0.40,
            "cpu": 0.20,
            "ram": 0.15,
            "motherboard": 0.11,
            "storage": 0.06,
            "psu": 0.05,
            "case": 0.03,
        },
        "requires_gpu": True,
    },
    "office work": {
        "label": "Office Work / Productivity",
        "description": "Snappy everyday multitasking, energy efficiency, quiet operation, budget conscious",
        "weights": {
            "cpu": 0.32,
            "motherboard": 0.20,
            "ram": 0.14,
            "storage": 0.14,
            "psu": 0.10,
            "case": 0.10,
        },
        "requires_gpu": False,
    },
    "general purpose": {
        "label": "General Purpose",
        "description": "Balanced everyday computing, multimedia, browsing, and light gaming",
        "weights": {
            "cpu": 0.28,
            "motherboard": 0.18,
            "ram": 0.14,
            "gpu": 0.18,
            "storage": 0.10,
            "psu": 0.06,
            "case": 0.06,
        },
        "requires_gpu": False,
    },
    "productivity": {
        "label": "Productivity",
        "description": "High multi-core CPU throughput for compilation, multitasking, and accelerated creative work",
        "weights": {
            "cpu": 0.34,
            "gpu": 0.16,
            "ram": 0.16,
            "motherboard": 0.13,
            "storage": 0.09,
            "psu": 0.06,
            "case": 0.04,
            "cooler": 0.02,
        },
        "requires_gpu": True,
    },
}


def _normalize_usage(usage_input: str) -> str:
    key = str(usage_input).strip().casefold()
    for k in USAGE_PROFILES:
        if k in key or key in k:
            return k
    if "game" in key:
        return "gaming"
    if "product" in key:
        return "productivity"
    if "code" in key or "program" in key or "dev" in key or "workstation" in key:
        return "programming"
    if "video" in key or "edit" in key or "content" in key:
        return "video editing"
    if "3d" in key or "render" in key:
        return "3d rendering"
    if "ml" in key or "ai" in key or "learning" in key:
        return "machine learning"
    if "office" in key or "study" in key:
        return "office work"
    return "general purpose"


def _get_priced_catalog(
    catalog: CatalogService,
    category: str,
    exclude_discontinued: bool = True,
    require_verified_indian_listing: bool = True,
) -> List[Dict[str, Any]]:
    items = catalog.get_components_by_category(category)
    priced = []
    for it in items:
        cid = it["component_id"]
        ms = catalog.get_market_status(cid)
        if exclude_discontinued and ms["lifecycle_status"] == "DISCONTINUED":
            continue
        if require_verified_indian_listing and ms["indian_market_status"] in {
            "NO_VERIFIED_INDIAN_LISTING",
            "PENDING_VERIFICATION",
        }:
            continue
        best_p = choose_best_price(
            cid,
            catalog.prices_lookup,
            prefer_available=True,
            allow_planning_estimates=False,
        )
        if best_p:
            specs = parse_specs(it.get("specs_json", {}))
            display_name = it.get("name") or f"{it.get('brand', '')} {it.get('model', '')}".strip()
            priced.append({
                **it,
                "name": display_name,
                "specs": specs,
                "price": best_p["price_inr"],
                "price_entry": best_p,
                "lifecycleStatus": ms["lifecycle_status"],
                "indianMarketStatus": ms["indian_market_status"],
            })
    # Sort primarily by price
    priced.sort(key=lambda x: x["price"])
    return priced


def _build_market_status_warning(
    lifecycle_status: str, indian_market_status: str, availability: str
) -> Optional[str]:
    warnings = []
    if lifecycle_status == "DISCONTINUED":
        warnings.append("Discontinued/legacy product; excluded from default new-purchase recommendations.")
    if indian_market_status == "NO_VERIFIED_INDIAN_LISTING":
        warnings.append("No verified Indian retail listing found; not confirmed for local purchase.")
    elif indian_market_status == "PENDING_VERIFICATION":
        warnings.append("Indian retail listing is pending direct product-page verification.")
    if availability == "unavailable":
        warnings.append("Recorded Indian seller listing is currently out of stock; price is historical evidence.")
    elif availability == "unknown":
        warnings.append("Current seller stock availability is unknown.")
    return " ".join(warnings) if warnings else None


def _enrich_component_metadata(
    comp: Dict[str, Any], catalog: CatalogService, perf_service: Any
) -> Dict[str, Any]:
    """Enriches a selected component with price details, empirical benchmarks, and ML estimates."""
    cid = comp.get("component_id", "")
    cat = comp.get("category", "").casefold()
    specs = parse_specs(comp.get("specs_json", comp.get("specs", {})))

    best_p = choose_best_price(cid, catalog.prices_lookup, prefer_available=True)
    price_val = best_p["price_inr"] if best_p else None

    # Empirical benchmark lookup (including archived legacy hardware for Upgrade Mode baselines)
    emp_bm = catalog.get_benchmark(cid) if hasattr(catalog, "get_benchmark") else catalog.benchmarks_lookup.get(cid)
    empirical_info = None
    if emp_bm:
        if cat == "cpu" and emp_bm.get("cinebench_r23_multi"):
            empirical_info = {
                "suite": emp_bm.get("benchmark_suite") or "Cinebench R23",
                "metric": emp_bm.get("benchmark_metric") or "Cinebench R23 Multi-Core",
                "score": float(emp_bm["cinebench_r23_multi"]),
                "source": emp_bm.get("benchmark_source") or "Recorded empirical observation",
                "source_url": emp_bm.get("source_url"),
                "recorded_at": emp_bm.get("recorded_at"),
            }
        elif cat == "gpu" and emp_bm.get("timespy_graphics"):
            empirical_info = {
                "suite": emp_bm.get("benchmark_suite") or "3DMark Time Spy",
                "metric": emp_bm.get("benchmark_metric") or "3DMark Time Spy Graphics",
                "score": float(emp_bm["timespy_graphics"]),
                "source": emp_bm.get("benchmark_source") or "Recorded empirical observation",
                "source_url": emp_bm.get("source_url"),
                "recorded_at": emp_bm.get("recorded_at"),
            }

    # Supervised ML Performance Prediction
    ml_info = None
    if cat == "cpu":
        pred_res = perf_service.predict_cpu(comp)
        if pred_res.get("status") == "available" and pred_res.get("score") is not None:
            ml_info = {
                "metric": "Predicted Cinebench R23 Multi-Core",
                "score": round(pred_res["score"], 1),
                "performanceIndex": normalize_benchmark_score(pred_res["score"], "cpu"),
                "normalizationVersion": NORMALIZATION_VERSION,
                "model": pred_res.get("model_name", "Ridge Regression (alpha=25.0)"),
                "status": "success",
                "reliabilityStatus": pred_res.get("reliability_status"),
                "coverageWarnings": pred_res.get("coverage_warnings", []),
                "errorRange": pred_res.get("error_range"),
                "influentialFeatures": pred_res.get("influential_features", [])[:3],
            }
        else:
            ml_info = {
                "metric": "Cinebench R23 Multi-Core",
                "model": pred_res.get("model_name", "Ridge Regression (alpha=25.0)"),
                "status": pred_res.get("status", "unavailable"),
                "reason": pred_res.get("message", "Prediction unavailable for this CPU"),
                "reliabilityStatus": pred_res.get("reliability_status", "UNSUPPORTED"),
                "coverageWarnings": pred_res.get("coverage_warnings", []),
                "errorRange": pred_res.get("error_range"),
                "influentialFeatures": pred_res.get("influential_features", [])[:3],
            }
    elif cat == "gpu":
        pred_res = perf_service.predict_gpu(comp)
        if pred_res.get("status") == "available" and pred_res.get("score") is not None:
            ml_info = {
                "metric": "Predicted 3DMark Time Spy Graphics",
                "score": round(pred_res["score"], 1),
                "performanceIndex": normalize_benchmark_score(pred_res["score"], "gpu"),
                "normalizationVersion": NORMALIZATION_VERSION,
                "model": pred_res.get("model_name", "Ridge Regression (alpha=0.1)"),
                "status": "success",
                "reliabilityStatus": pred_res.get("reliability_status"),
                "coverageWarnings": pred_res.get("coverage_warnings", []),
                "errorRange": pred_res.get("error_range"),
                "influentialFeatures": pred_res.get("influential_features", [])[:3],
            }
        else:
            ml_info = {
                "metric": "3DMark Time Spy Graphics",
                "model": pred_res.get("model_name", "Ridge Regression (alpha=0.1)"),
                "status": pred_res.get("status", "unavailable"),
                "reason": pred_res.get("message", "Prediction unavailable for this GPU"),
                "reliabilityStatus": pred_res.get("reliability_status", "UNSUPPORTED"),
                "coverageWarnings": pred_res.get("coverage_warnings", []),
                "errorRange": pred_res.get("error_range"),
                "influentialFeatures": pred_res.get("influential_features", [])[:3],
            }

    display_name = comp.get("name") or f"{comp.get('brand', '')} {comp.get('model', '')}".strip()
    ms = catalog.get_market_status(cid)
    availability = best_p.get("availability") if best_p else "unknown"
    lifecycle_status = ms.get("lifecycle_status", "UNKNOWN")
    indian_market_status = ms.get("indian_market_status", "UNKNOWN")
    return {
        "component_id": cid,
        "category": cat,
        "name": display_name,
        "brand": comp.get("brand", ""),
        "model": comp.get("model", ""),
        "specs": specs,
        "price": price_val,
        "seller": best_p.get("seller") if best_p else "Unknown",
        "sourceUrl": best_p.get("source_url") if best_p else None,
        "availability": availability,
        "priceBasis": best_p.get("price_basis") if best_p else "None",
        "lifecycleStatus": lifecycle_status,
        "indianMarketStatus": indian_market_status,
        "marketStatusNote": ms.get("evidence_note"),
        "marketStatusWarning": _build_market_status_warning(
            lifecycle_status, indian_market_status, availability
        ),
        "empiricalBenchmark": empirical_info,
        "mlPrediction": ml_info,
    }


def _find_alternatives(
    category: str,
    selected_comp: Dict[str, Any],
    all_selected: Dict[str, Dict[str, Any]],
    catalog: CatalogService,
    limit: int = 4,
) -> List[Dict[str, Any]]:
    """Finds top compatible alternative components for the properties panel replacement drawer."""
    candidates = _get_priced_catalog(catalog, category)
    sel_id = selected_comp.get("component_id")
    compatible_alts = []

    # Temporary build dictionary for testing candidate compatibility
    test_build = dict(all_selected)

    for cand in candidates:
        if cand["component_id"] == sel_id:
            continue
        test_build[category] = cand
        if category == "ram" and "motherboard" in test_build:
            mb_ram = check_motherboard_ram(test_build["motherboard"].get("specs", {}), cand.get("specs", {}))
            if mb_ram.status != "compatible":
                continue
        elif category == "motherboard":
            mb_tokens = _ram_generation_tokens(cand.get("specs", {}).get("ram_type"))
            if len(mb_tokens) != 1:
                continue
        compat = evaluate_component_compatibility(cand, test_build)
        if compat["status"] != "incompatible":
            best_p = choose_best_price(cand["component_id"], catalog.prices_lookup, prefer_available=True)
            compatible_alts.append({
                "id": cand["component_id"],
                "name": cand["name"],
                "brand": cand.get("brand", ""),
                "price": best_p["price_inr"] if best_p else cand["price"],
                "specs": cand["specs"],
            })
            if len(compatible_alts) >= limit:
                break

    return compatible_alts


def _is_ram_compatible_with_system(
    ram_cand: Dict[str, Any],
    context: Dict[str, Dict[str, Any]],
) -> Tuple[bool, bool]:
    """
    Validates a RAM candidate strictly against motherboard (authoritative) and CPU (additional).
    Returns (is_compatible, unknown_motherboard_spec).
    """
    ram_specs = parse_specs(ram_cand.get("specs_json", ram_cand.get("specs", {})))
    ram_tokens = _ram_generation_tokens(ram_specs.get("ram_type"))
    if len(ram_tokens) != 1:
        return False, False

    mb = context.get("motherboard")
    cpu = context.get("cpu")

    if not mb:
        # Motherboard determines physical RAM slot standard; missing motherboard cannot confirm compatibility.
        return False, True

    mb_specs = parse_specs(mb.get("specs_json", mb.get("specs", {})))
    mb_ram = check_motherboard_ram(mb_specs, ram_specs)
    if mb_ram.status == "incompatible":
        return False, False
    if mb_ram.status == "unknown":
        mb_tokens = _ram_generation_tokens(mb_specs.get("ram_type"))
        if len(mb_tokens) != 1:
            return False, True
        return False, False

    if cpu:
        cpu_specs = parse_specs(cpu.get("specs_json", cpu.get("specs", {})))
        full_ram = check_cpu_motherboard_ram(cpu_specs, mb_specs, ram_specs)
        if full_ram.status == "incompatible":
            return False, False

    compat = evaluate_component_compatibility(ram_cand, context)
    if compat.get("status") == "incompatible":
        return False, False
    return True, False


_DEPENDENCY_CHECK_ORDER = ("motherboard", "ram", "cpu", "cooler", "storage", "gpu", "psu", "case")


def _component_incompatibilities(
    cat: str,
    comp: Dict[str, Any],
    components: Dict[str, Dict[str, Any]],
) -> List[str]:
    """Collects non-PSU false-positive compatibility failures for `cat` against `components`."""
    incompat_reasons: List[str] = []
    res_forward = evaluate_component_compatibility(comp, components)
    for chk in res_forward.get("checks", []):
        if chk.get("status") == "incompatible":
            pair_name = chk.get("pair", "")
            if cat != "psu" and pair_name.startswith("PSU"):
                continue
            incompat_reasons.append(chk.get("reason", "Incompatible pairing"))

    for other_cat, other_comp in components.items():
        if other_cat != cat and not other_comp.get("_reusable", False):
            res_back = evaluate_component_compatibility(other_comp, {cat: comp})
            for chk in res_back.get("checks", []):
                if chk.get("status") == "incompatible":
                    pair_name = chk.get("pair", "")
                    if cat != "psu" and pair_name.startswith("PSU"):
                        continue
                    reason = chk.get("reason", "Incompatible pairing")
                    if reason not in incompat_reasons:
                        incompat_reasons.append(reason)
    return incompat_reasons


def _resolve_upgrade_dependencies(
    components: Dict[str, Dict[str, Any]],
    catalog: CatalogService,
    perf_service: Any,
    pre_resolved: Optional[set] = None,
    pre_unresolved: Optional[List[str]] = None,
    exclude_cat: Optional[str] = None,
    include_active_roles: bool = False,
) -> Tuple[int, set, List[str]]:
    """Bounded multi-pass dependency resolver shared by upgrade generation and replacement."""
    resolved_dependencies: set = set(pre_resolved or set())
    locked_unresolved = set(pre_unresolved or [])
    unresolved_categories: List[str] = list(pre_unresolved or [])
    added_cost = 0
    order_rank = {c: idx for idx, c in enumerate(_DEPENDENCY_CHECK_ORDER)}

    for _pass_num in range(1, 4):
        changed_in_pass = False
        recheck_cats = [
            cat for cat, comp in components.items()
            if cat != exclude_cat
            and cat not in resolved_dependencies
            and (
                comp.get("_reusable") is True
                or (include_active_roles and comp.get("upgrade_role") in ("dependency", "primary"))
            )
        ]
        recheck_cats.sort(key=lambda c: order_rank.get(c, 99))

        for cat in recheck_cats:
            comp = components[cat]
            # If a retained motherboard already matches CPU and non-RAM components (no platform conflict),
            # never replace the motherboard due to an incompatible retained RAM kit; resolve RAM instead.
            if cat == "motherboard" and comp.get("_reusable") is True and "ram" in components:
                non_ram_ctx = {
                    k: v for k, v in components.items()
                    if not (k == "ram" and v.get("_reusable") is True)
                }
                if not _component_incompatibilities("motherboard", comp, non_ram_ctx):
                    continue

            incompat_reasons = _component_incompatibilities(cat, comp, components)
            if incompat_reasons:
                reason_text = "; ".join(incompat_reasons)
                dep_cand = _find_compatible_dependency_candidate(cat, components, catalog)
                if dep_cand:
                    prev_role = comp.get("upgrade_role")
                    enr_cand = _enrich_component_metadata(dep_cand, catalog, perf_service)
                    enr_cand["_reusable"] = False
                    enr_cand["upgrade_role"] = "primary" if (include_active_roles and prev_role == "primary") else "dependency"
                    enr_cand["dependency_reason"] = f"Required replacement: {reason_text}"
                    enr_cand["alternatives"] = _find_alternatives(cat, dep_cand, components, catalog, limit=4)
                    components[cat] = enr_cand
                    added_cost += enr_cand["price"] or 0
                    resolved_dependencies.add(cat)
                    if cat in unresolved_categories and cat not in locked_unresolved:
                        unresolved_categories.remove(cat)
                    changed_in_pass = True
                    logger.info("Resolved dependency for %s: %s (Reason: %s)", cat, enr_cand["name"], reason_text)
                else:
                    comp["upgrade_role"] = "unresolved"
                    comp["dependency_reason"] = f"Unresolved incompatibility: {reason_text}"
                    if cat not in unresolved_categories:
                        unresolved_categories.append(cat)
                    logger.warning("No compatible candidate found in catalog for dependent %s: %s", cat, reason_text)
            elif cat in unresolved_categories and cat not in locked_unresolved:
                unresolved_categories.remove(cat)
                comp["upgrade_role"] = "retained" if comp.get("_reusable") else "primary"
                comp["dependency_reason"] = None

        if not changed_in_pass:
            break

    # Clear any provisional unresolved flags resolved later in the same pass
    for cat in list(unresolved_categories):
        if cat in locked_unresolved or cat not in components:
            continue
        comp = components[cat]
        if not _component_incompatibilities(cat, comp, components):
            unresolved_categories.remove(cat)
            comp["upgrade_role"] = "retained" if comp.get("_reusable") else "primary"
            comp["dependency_reason"] = None

    return added_cost, resolved_dependencies, unresolved_categories


def _find_compatible_dependency_candidate(
    cat: str,
    proposed_components: Dict[str, Dict[str, Any]],
    catalog: CatalogService,
) -> Optional[Dict[str, Any]]:
    """
    Finds the most cost-effective candidate component in the priced catalog
    that is strictly compatible with the current proposed configuration.
    Supports multi-hop chained dependencies (e.g., Motherboard relaxing retained RAM
    so that a new socket can be chosen and RAM updated subsequently).
    """
    candidates = _get_priced_catalog(catalog, cat)
    cpu_comp = proposed_components.get("cpu")
    cpu_rt = cpu_comp.get("specs", {}).get("ram_type") if cpu_comp else None

    # Pass 1: strictly compatible with all current components (including retained ones)
    for cand in candidates:
        if cat == "ram":
            is_ram_ok, _ = _is_ram_compatible_with_system(cand, proposed_components)
            if not is_ram_ok:
                continue
        elif cat == "motherboard":
            cand_rt_tokens = _ram_generation_tokens(cand.get("specs", {}).get("ram_type"))
            if cand_rt_tokens and len(cand_rt_tokens) != 1:
                continue
            if cpu_rt:
                cpu_rt_set = _ram_generation_tokens(cpu_rt)
                if cpu_rt_set and cand_rt_tokens and not (cpu_rt_set & cand_rt_tokens):
                    continue

        test_build = dict(proposed_components)
        test_build[cat] = cand
        # Verify candidate compatibility against test_build
        res = evaluate_component_compatibility(cand, test_build)
        if res.get("status") == "incompatible":
            continue

        # Also verify reverse checks from every other component against cand
        incompat_detected = False
        for oc, ocomp in test_build.items():
            if oc != cat and ocomp:
                r_check = evaluate_component_compatibility(ocomp, {cat: cand})
                if r_check.get("status") == "incompatible":
                    incompat_detected = True
                    break
        if not incompat_detected:
            return cand

    # Pass 2: if cat == 'motherboard' and retained RAM was the blocker, allow candidates
    # where the motherboard matches CPU ONLY when current motherboard truly conflicts with non-RAM parts
    # (e.g., CPU socket or CPU memory generation changed). Never swap a DDR4 board for another DDR4 board
    # just because retained RAM is wrong.
    if cat == "motherboard" and proposed_components.get("ram", {}).get("_reusable"):
        test_without_retained_ram = {k: v for k, v in proposed_components.items() if k != "ram"}
        current_mb = proposed_components.get("motherboard")
        if current_mb and not _component_incompatibilities("motherboard", current_mb, test_without_retained_ram):
            return None
        for cand in candidates:
            cand_rt_tokens = _ram_generation_tokens(cand.get("specs", {}).get("ram_type"))
            if cand_rt_tokens and len(cand_rt_tokens) != 1:
                continue
            if cpu_rt:
                cpu_rt_set = _ram_generation_tokens(cpu_rt)
                if cpu_rt_set and cand_rt_tokens and not (cpu_rt_set & cand_rt_tokens):
                    continue

            test_build = dict(test_without_retained_ram)
            test_build[cat] = cand
            res = evaluate_component_compatibility(cand, test_build)
            if res.get("status") == "incompatible":
                continue
            incompat_detected = False
            for oc, ocomp in test_build.items():
                if oc != cat and ocomp:
                    r_check = evaluate_component_compatibility(ocomp, {cat: cand})
                    if r_check.get("status") == "incompatible":
                        incompat_detected = True
                        break
            if not incompat_detected:
                return cand

    return None


def _cpu_has_igpu(cpu_item: Dict[str, Any]) -> bool:
    """Returns True when the CPU specs indicate an integrated graphics unit."""
    igpu = cpu_item.get("specs", {}).get("integrated_graphics")
    if igpu is None or isinstance(igpu, bool):
        return bool(igpu)
    return str(igpu).strip().casefold() not in {"", "none", "null", "false", "no", "n/a", "0"}


def _insufficient_budget_response(
    budget_inr: int, usage_label: str, min_cost: Optional[int]
) -> Dict[str, Any]:
    msg = (
        f"Requested budget ₹{budget_inr:,} cannot accommodate a complete compatible {usage_label} build (minimum compatible build totals ₹{min_cost:,})."
        if min_cost is not None
        else f"No complete compatible {usage_label} PC configuration is currently available in the priced catalog."
    )
    return {
        "error": True,
        "message": msg,
        "nodes": [],
        "edges": [],
        "summary": {
            "total": min_cost or 0,
            "minimumBuildCost": min_cost,
            "budget": budget_inr,
            "status": "insufficient_budget",
        },
    }


def _ram_type_tokens(raw_val: Any) -> set[str]:
    """Splits a component RAM generation specification like 'DDR4/DDR5' into normalized tokens."""
    return {tok.strip().casefold() for tok in str(raw_val or "").split("/") if tok.strip()}


def _ram_types_compatible(req_a: Any, req_b: Any) -> bool:
    """Returns True when two optional RAM generation specs share at least one generation."""
    tok_a = _ram_type_tokens(req_a)
    tok_b = _ram_type_tokens(req_b)
    if not tok_a or not tok_b:
        return True
    return bool(tok_a & tok_b)


def generate_build_recommendation(
    usage_input: str,
    budget_inr: int,
    catalog: Optional[CatalogService] = None,
    perf_service: Optional[Any] = None,
    include_extra_storage: bool = False,
) -> Dict[str, Any]:
    """
    Executes staged bounded recommendation for a new PC build.
    Returns:
        {
            "nodes": [...],
            "edges": [...],
            "summary": {...},
            "components": {...},
            "build_valid": bool,
            "notes": [...]
        }
    """
    if catalog is None:
        catalog = CatalogService.get_instance()
    if perf_service is None:
        perf_service = get_performance_service()

    usage_key = _normalize_usage(usage_input)
    profile = USAGE_PROFILES[usage_key]
    weights = profile["weights"]

    # Fetch priced candidates per category (each sorted ascending by verified INR price)
    priced_cpus = _get_priced_catalog(catalog, "cpu")
    priced_mobos = _get_priced_catalog(catalog, "motherboard")
    priced_rams = _get_priced_catalog(catalog, "ram")
    priced_gpus = _get_priced_catalog(catalog, "gpu")
    priced_storages = _get_priced_catalog(catalog, "storage")
    priced_psus = _get_priced_catalog(catalog, "psu")
    priced_cases = _get_priced_catalog(catalog, "case")
    priced_coolers = _get_priced_catalog(catalog, "cooler")

    selected: Dict[str, Dict[str, Any]] = {}
    notes: List[str] = []
    workload_profile = resolve_workload_profile(usage_input)
    needs_gpu = profile["requires_gpu"] or (budget_inr >= 45000)

    required_pools = [
        ("cpu", priced_cpus),
        ("motherboard", priced_mobos),
        ("ram", priced_rams),
        ("storage", priced_storages),
        ("psu", priced_psus),
        ("case", priced_cases),
    ]
    if needs_gpu and "gpu" in weights:
        required_pools.append(("gpu", priced_gpus))

    missing_cats = [name for name, pool in required_pools if not pool]
    if missing_cats:
        return {
            "error": True,
            "message": f"Catalog currently lacks eligible priced {', '.join(missing_cats)} components for a complete {profile['label']} build.",
            "nodes": [],
            "edges": [],
            "summary": {
                "total": 0,
                "budget": budget_inr,
                "status": "insufficient_budget",
                "minimumBuildCost": None,
            },
        }

    # -------------------------------------------------------------------------
    # Stage 1 & 4 (Bounded Price- & Compatibility-Aware CPU + GPU Pair Selection)
    # Computes actual minimum compatible supporting-component cost per candidate
    # build from real catalog prices and compatibility checks rather than any
    # hardcoded INR threshold.
    # -------------------------------------------------------------------------
    global_min_supporting = sum(
        lst[0]["price"] if lst else 0
        for lst in (priced_mobos, priced_rams, priced_storages, priced_psus, priced_cases)
    )
    max_pair_budget = max(0, budget_inr - global_min_supporting)

    def _pick_min_compatible_part(
        items: List[Dict[str, Any]], ctx: Dict[str, Any], prefer_strict: bool = True
    ) -> Optional[Dict[str, Any]]:
        if not items:
            return None
        if prefer_strict:
            for it in items:
                if evaluate_component_compatibility(it, ctx)["status"] == "compatible":
                    return it
        for it in items:
            if evaluate_component_compatibility(it, ctx)["status"] != "incompatible":
                return it
        return None

    def _assemble_minimum_compatible_build(
        cpu_item: Dict[str, Any], gpu_item: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Dict[str, Any]]]:
        partial: Dict[str, Dict[str, Any]] = {"cpu": cpu_item}
        if gpu_item is not None:
            if evaluate_component_compatibility(gpu_item, partial)["status"] == "incompatible":
                return None
            partial["gpu"] = gpu_item

        min_mobo = None
        if priced_mobos:
            for mb in priced_mobos:
                if evaluate_component_compatibility(mb, partial)["status"] == "incompatible":
                    continue
                if not _ram_types_compatible(cpu_item["specs"].get("ram_type"), mb["specs"].get("ram_type")):
                    continue
                min_mobo = mb
                break
            if min_mobo is None:
                return None
            partial["motherboard"] = min_mobo

        if priced_rams:
            mb_ram_raw = min_mobo["specs"].get("ram_type") if min_mobo else cpu_item["specs"].get("ram_type")
            min_ram = None
            for ram in priced_rams:
                if evaluate_component_compatibility(ram, partial)["status"] == "incompatible":
                    continue
                if not _ram_types_compatible(mb_ram_raw or cpu_item["specs"].get("ram_type"), ram["specs"].get("ram_type")):
                    continue
                min_ram = ram
                break
            if min_ram is None:
                return None
            partial["ram"] = min_ram

        if priced_storages:
            min_storage = _pick_min_compatible_part(priced_storages, partial, prefer_strict=True)
            if min_storage is None:
                return None
            partial["storage"] = min_storage

        if priced_psus:
            min_psu = _pick_min_compatible_part(priced_psus, partial, prefer_strict=True)
            if min_psu is None:
                return None
            partial["psu"] = min_psu

        cpu_tdp_val = float(cpu_item["specs"].get("tdp_w", 65) or 65)
        need_clr = cpu_tdp_val > 65 or budget_inr >= 60000
        if priced_cases:
            best_cc: Optional[Tuple[int, int, Dict[str, Any], Optional[Dict[str, Any]]]] = None
            for cs in priced_cases:
                cs_compat = evaluate_component_compatibility(cs, partial)["status"]
                if cs_compat == "incompatible":
                    continue
                strict_rank = 0 if cs_compat == "compatible" else 1
                if need_clr and priced_coolers:
                    clr_item = _pick_min_compatible_part(priced_coolers, {**partial, "case": cs}, prefer_strict=True)
                    if clr_item is None:
                        continue
                    cand_tuple = (strict_rank, cs["price"] + clr_item["price"], cs, clr_item)
                else:
                    cand_tuple = (strict_rank, cs["price"], cs, None)
                if best_cc is None or cand_tuple < best_cc:
                    best_cc = cand_tuple
                if best_cc[0] == 0:
                    break
            if best_cc is None:
                return None
            partial["case"] = best_cc[2]
            if best_cc[3] is not None:
                partial["cooler"] = best_cc[3]
        elif need_clr and priced_coolers:
            clr_item = _pick_min_compatible_part(priced_coolers, partial, prefer_strict=True)
            if clr_item is None:
                return None
            partial["cooler"] = clr_item

        if validate_full_build(partial)["status"] == "incompatible":
            return None
        return partial

    def _estimate_compatible_supporting_cost(
        cpu_item: Dict[str, Any], gpu_item: Optional[Dict[str, Any]]
    ) -> Optional[int]:
        min_build = _assemble_minimum_compatible_build(cpu_item, gpu_item)
        if min_build is None:
            return None
        core_cost = cpu_item["price"] + (gpu_item["price"] if gpu_item is not None else 0)
        return sum(v["price"] for v in min_build.values()) - core_cost

    def _find_minimum_compatible_catalog_build(
        with_gpu: Optional[bool] = None,
        require_igpu: bool = False,
    ) -> Optional[Tuple[int, Dict[str, Dict[str, Any]]]]:
        use_gpu = (needs_gpu and "gpu" in weights) if with_gpu is None else with_gpu
        cpu_candidates = [c for c in priced_cpus if not require_igpu or _cpu_has_igpu(c)][:25]
        gpu_candidates: List[Optional[Dict[str, Any]]] = (
            priced_gpus[:15] if use_gpu else [None]
        )
        if not cpu_candidates or (use_gpu and not gpu_candidates):
            return None
        best_res: Optional[Tuple[int, Dict[str, Dict[str, Any]]]] = None
        cheapest_gpu = gpu_candidates[0]["price"] if (gpu_candidates and gpu_candidates[0] is not None) else 0
        for cpu_item in cpu_candidates:
            if best_res is not None and (cpu_item["price"] + cheapest_gpu + global_min_supporting) >= best_res[0]:
                break
            for gpu_item in gpu_candidates:
                gpu_p = gpu_item["price"] if gpu_item is not None else 0
                if best_res is not None and (cpu_item["price"] + gpu_p + global_min_supporting) >= best_res[0]:
                    break
                build = _assemble_minimum_compatible_build(cpu_item, gpu_item)
                if build is None:
                    continue
                total = sum(v["price"] for v in build.values())
                if best_res is None or total < best_res[0]:
                    best_res = (total, build)
        return best_res

    def _shortlist_candidates(items: List[Dict[str, Any]], cat_name: str, max_budget: float, limit: int = 12):
        scored_items = []
        for it in items:
            if it["price"] <= max_budget:
                pred = perf_service.predict_cpu(it) if cat_name == "cpu" else perf_service.predict_gpu(it)
                has_ml = 1 if (pred.get("status") == "available" and pred.get("score")) else 0
                rel_tier = 1 if pred.get("reliability_status") in ("SUPPORTED", "LIMITED EVIDENCE") else 0
                raw_sc = pred.get("score") if has_ml else (
                    float(it["specs"].get("cores", 4)) * 1000.0
                    if cat_name == "cpu"
                    else float(it["specs"].get("vram_gb", 4) or 4) * 1000.0
                )
                scored_items.append((has_ml, rel_tier, raw_sc, -it["price"], it, pred))
        if not scored_items:
            return []
        by_perf = sorted(scored_items, key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
        by_value = sorted(scored_items, key=lambda x: (x[0], x[1], x[2] / max(1, x[4]["price"])), reverse=True)
        by_price = sorted(scored_items, key=lambda x: (x[4]["price"], -x[2]))
        chosen = []
        seen_ids = set()
        for entry in by_perf[: max(1, limit // 3)] + by_value[: max(1, limit // 2)] + by_price[:limit]:
            cid = entry[4]["component_id"]
            if cid not in seen_ids:
                seen_ids.add(cid)
                chosen.append((entry[4], entry[5], entry[0], entry[1], entry[2]))
            if len(chosen) >= limit:
                break
        return chosen

    best_cpu = None
    best_gpu = None
    supporting_reserve = global_min_supporting
    combined_cpu_gpu_budget = max_pair_budget
    min_compatible_build: Optional[Dict[str, Dict[str, Any]]] = None

    if needs_gpu and "gpu" in weights and priced_cpus and priced_gpus:
        cheapest_discrete_floor = priced_cpus[0]["price"] + priced_gpus[0]["price"] + global_min_supporting
        pair_candidates = []
        if budget_inr >= cheapest_discrete_floor:
            cpu_pool = _shortlist_candidates(priced_cpus, "cpu", max_pair_budget, limit=12)
            gpu_pool = _shortlist_candidates(priced_gpus, "gpu", max_pair_budget, limit=12)
            for cpu_item, cpu_pred, c_ml, c_rel, c_raw in cpu_pool:
                for gpu_item, gpu_pred, g_ml, g_rel, g_raw in gpu_pool:
                    pair_cost = cpu_item["price"] + gpu_item["price"]
                    if pair_cost > max_pair_budget:
                        continue
                    supp_cost = _estimate_compatible_supporting_cost(cpu_item, gpu_item)
                    if supp_cost is None or (pair_cost + supp_cost) > budget_inr:
                        continue
                    ws = compute_overall_workload_score(cpu_pred, gpu_pred, workload_profile.name)
                    ov_score = ws.get("overall_performance_score")
                    has_full_ml = 1 if (c_ml and g_ml and ov_score is not None) else 0
                    rel_ok = 1 if (c_rel and g_rel) else 0
                    fallback_sc = (c_raw * workload_profile.cpu_weight + g_raw * workload_profile.gpu_weight)
                    rank_val = ov_score if has_full_ml else fallback_sc
                    pair_candidates.append((has_full_ml, rel_ok, rank_val, -pair_cost, cpu_item, gpu_item, ws, supp_cost))

        if pair_candidates:
            pair_candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
            _, _, _, _, best_cpu, best_gpu, chosen_ws, supporting_reserve = pair_candidates[0]
            combined_cpu_gpu_budget = max(0, budget_inr - supporting_reserve)
            notes.append(
                f"Workload-aware selection ({workload_profile.name}: CPU {workload_profile.cpu_weight:.2f} / GPU {workload_profile.gpu_weight:.2f}) "
                f"paired {best_cpu['name']} (₹{best_cpu['price']:,}) with {best_gpu['name']} (₹{best_gpu['price']:,}) "
                f"reserving ₹{supporting_reserve:,} for compatible supporting components within ₹{budget_inr:,} budget."
            )
        else:
            min_disc_res = _find_minimum_compatible_catalog_build(with_gpu=True)
            if min_disc_res is not None and budget_inr >= min_disc_res[0]:
                min_compatible_build = min_disc_res[1]
                best_cpu = min_compatible_build["cpu"]
                best_gpu = min_compatible_build.get("gpu")
                supporting_reserve = min_disc_res[0] - best_cpu["price"] - (best_gpu["price"] if best_gpu else 0)
                combined_cpu_gpu_budget = max(0, budget_inr - supporting_reserve)
            else:
                # Budget cannot fit a discrete GPU: fall back cleanly to an integrated-graphics APU build if affordable
                min_igpu_res = _find_minimum_compatible_catalog_build(with_gpu=False, require_igpu=True)
                if min_igpu_res is None or budget_inr < min_igpu_res[0]:
                    min_cost = min_igpu_res[0] if min_igpu_res is not None else (min_disc_res[0] if min_disc_res else None)
                    return _insufficient_budget_response(budget_inr, profile["label"], min_cost)
                needs_gpu = False
                min_compatible_build = min_igpu_res[1]
                igpu_cpus = [c for c in priced_cpus if _cpu_has_igpu(c)]
                igpu_pool = _shortlist_candidates(igpu_cpus, "cpu", max_pair_budget, limit=12)
                feasible_igpus = []
                for cpu_item, _, c_ml, c_rel, c_raw in igpu_pool:
                    supp_cost = _estimate_compatible_supporting_cost(cpu_item, None)
                    if supp_cost is not None and (cpu_item["price"] + supp_cost) <= budget_inr:
                        feasible_igpus.append((c_ml, c_rel, c_raw, -cpu_item["price"], cpu_item, supp_cost))
                if feasible_igpus:
                    feasible_igpus.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
                    best_cpu = feasible_igpus[0][4]
                    supporting_reserve = feasible_igpus[0][5]
                else:
                    best_cpu = min_compatible_build["cpu"]
                    supporting_reserve = min_igpu_res[0] - best_cpu["price"]
                disc_note = f" (₹{min_disc_res[0]:,})" if min_disc_res is not None else ""
                notes.append(
                    f"Budget ₹{budget_inr:,} is below the cheapest discrete-GPU {profile['label']} build{disc_note}; "
                    f"selected integrated-graphics APU ({best_cpu['name']}) within budget."
                )

    if best_cpu is None:
        cpu_pool = _shortlist_candidates(priced_cpus, "cpu", max_pair_budget, limit=12)
        feasible_cpus = []
        for cpu_item, _, c_ml, c_rel, c_raw in cpu_pool:
            supp_cost = _estimate_compatible_supporting_cost(cpu_item, None)
            if supp_cost is not None and (cpu_item["price"] + supp_cost) <= budget_inr:
                feasible_cpus.append((c_ml, c_rel, c_raw, -cpu_item["price"], cpu_item, supp_cost))
        if feasible_cpus:
            feasible_cpus.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
            best_cpu = feasible_cpus[0][4]
            supporting_reserve = feasible_cpus[0][5]
        else:
            min_res = _find_minimum_compatible_catalog_build(with_gpu=False)
            if min_res is None or budget_inr < min_res[0]:
                min_cost = min_res[0] if min_res is not None else None
                return _insufficient_budget_response(budget_inr, profile["label"], min_cost)
            min_compatible_build = min_res[1]
            best_cpu = min_compatible_build["cpu"]
            supporting_reserve = min_res[0] - best_cpu["price"]
        notes.append(f"Selected {best_cpu['name']} based on {profile['label']} computing profile.")

    if min_compatible_build is None:
        min_compatible_build = _assemble_minimum_compatible_build(best_cpu, best_gpu) or {}

    selected["cpu"] = best_cpu

    def _min_compatible_price(items: List[Dict[str, Any]], ctx: Dict[str, Any], strict: bool = False) -> int:
        chosen = _pick_min_compatible_part(items, ctx, prefer_strict=strict)
        return int(chosen["price"]) if chosen else (int(items[0]["price"]) if items else 0)

    def _max_stage_budget(future_cats: List[str]) -> float:
        ctx = dict(selected)
        if best_gpu is not None and "gpu" not in ctx:
            ctx["gpu"] = best_gpu
        spent = sum(it["price"] for it in ctx.values())
        cpu_ram_req = best_cpu["specs"].get("ram_type", "")
        mb_ram_req = ctx["motherboard"]["specs"].get("ram_type", "") if "motherboard" in ctx else cpu_ram_req
        compat_rams_for_reserve = [
            r for r in priced_rams
            if _ram_types_compatible(mb_ram_req or cpu_ram_req, r["specs"].get("ram_type", ""))
        ] or priced_rams
        cat_lists = {
            "ram": (compat_rams_for_reserve, False),
            "storage": (priced_storages, True),
            "psu": (priced_psus, True),
            "case": (priced_cases, True),
        }
        future_reserve = sum(
            _min_compatible_price(cat_lists[c][0], ctx, strict=cat_lists[c][1])
            for c in future_cats
            if c in cat_lists
        )
        if "cooler" not in ctx and (float(best_cpu["specs"].get("tdp_w", 65) or 65) > 65 or budget_inr >= 60000):
            future_reserve += _min_compatible_price(priced_coolers, ctx, strict=True)
        return max(0.0, budget_inr - spent - future_reserve)

    # -------------------------------------------------------------------------
    # Stage 2: Motherboard Selection (Must match CPU Socket & RAM generation)
    # -------------------------------------------------------------------------
    target_mobo_budget = budget_inr * weights["motherboard"]
    max_mobo_budget = _max_stage_budget(["ram", "storage", "psu", "case"])
    cpu_ram_type = best_cpu["specs"].get("ram_type", "")
    compatible_mobos = []
    for mb in priced_mobos:
        compat = evaluate_component_compatibility(mb, selected)
        if compat["status"] != "incompatible":
            mb_ram_type = mb["specs"].get("ram_type", "")
            if not _ram_types_compatible(cpu_ram_type, mb_ram_type):
                continue
            diff = abs(mb["price"] - target_mobo_budget)
            compatible_mobos.append((diff, mb))

    in_budget_mobos = [m for m in compatible_mobos if m[1]["price"] <= max_mobo_budget]
    if in_budget_mobos:
        in_budget_mobos.sort(key=lambda x: x[0])
        best_mobo = in_budget_mobos[0][1]
    elif compatible_mobos:
        compatible_mobos.sort(key=lambda x: x[1]["price"])
        best_mobo = compatible_mobos[0][1]
    else:
        best_mobo = min_compatible_build.get("motherboard") or priced_mobos[0]

    selected["motherboard"] = best_mobo
    notes.append(f"Selected motherboard {best_mobo['name']} matching socket {best_cpu['specs'].get('socket', '')}.")

    # -------------------------------------------------------------------------
    # Stage 3: RAM Selection (Must match Motherboard & CPU RAM type)
    # -------------------------------------------------------------------------
    target_ram_budget = budget_inr * weights["ram"]
    max_ram_budget = _max_stage_budget(["storage", "psu", "case"])
    mb_ram_type = best_mobo["specs"].get("ram_type", "")
    compatible_rams = []
    for ram in priced_rams:
        compat = evaluate_component_compatibility(ram, selected)
        if compat["status"] != "incompatible":
            r_type = ram["specs"].get("ram_type", "")
            if not _ram_types_compatible(mb_ram_type or cpu_ram_type, r_type):
                continue
            cap_gb = float(ram["specs"].get("capacity_gb", 16) or 16)
            # Prefer 32GB if budget >= 85,000, else 16GB
            pref_cap = 32 if budget_inr >= 85000 else 16
            cap_score = 1000 if cap_gb == pref_cap else 500
            diff = -abs(ram["price"] - target_ram_budget)
            compatible_rams.append((cap_score, diff, ram))

    in_budget_rams = [r for r in compatible_rams if r[2]["price"] <= max_ram_budget]
    if in_budget_rams:
        in_budget_rams.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best_ram = in_budget_rams[0][2]
    elif compatible_rams:
        compatible_rams.sort(key=lambda x: x[2]["price"])
        best_ram = compatible_rams[0][2]
    else:
        best_ram = min_compatible_build.get("ram") or priced_rams[0]

    selected["ram"] = best_ram
    notes.append(f"Selected {best_ram['name']} ({best_ram['specs'].get('ram_type', 'DDR4')}) memory kit.")

    # -------------------------------------------------------------------------
    # Stage 4: GPU Selection (Use pair-selected GPU if available)
    # -------------------------------------------------------------------------
    if needs_gpu and "gpu" in weights:
        if best_gpu is None:
            best_gpu = min_compatible_build.get("gpu") or priced_gpus[0]

        selected["gpu"] = best_gpu
        notes.append(f"Selected {best_gpu['name']} to meet graphical demands for {profile['label']}.")

    # -------------------------------------------------------------------------
    # Stage 5: Storage Selection (NVMe / strict compatibility preferred within budget)
    # -------------------------------------------------------------------------
    target_storage_budget = budget_inr * weights["storage"]
    max_storage_budget = _max_stage_budget(["psu", "case"])
    compatible_storages = []
    for st in priced_storages:
        compat = evaluate_component_compatibility(st, selected)
        if compat["status"] != "incompatible":
            strict_rank = 1 if compat["status"] == "compatible" else 0
            cap_gb = float(st["specs"].get("capacity_gb", 500) or 500)
            diff = -abs(st["price"] - target_storage_budget)
            compatible_storages.append((strict_rank, cap_gb, diff, st))

    in_budget_storages = [s for s in compatible_storages if s[3]["price"] <= max_storage_budget]
    if in_budget_storages:
        in_budget_storages.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        best_storage = in_budget_storages[0][3]
    elif compatible_storages:
        compatible_storages.sort(key=lambda x: (x[3]["price"], -x[0]))
        best_storage = compatible_storages[0][3]
    else:
        best_storage = min_compatible_build.get("storage") or priced_storages[0]

    selected["storage"] = best_storage
    notes.append(f"Selected {best_storage['name']} high-speed storage.")

    # -------------------------------------------------------------------------
    # Stage 6: PSU Selection (Wattage headroom check)
    # -------------------------------------------------------------------------
    target_psu_budget = budget_inr * weights["psu"]
    max_psu_budget = _max_stage_budget(["case"])
    compatible_psus = []
    for psu in priced_psus:
        compat = evaluate_component_compatibility(psu, selected)
        if compat["status"] != "incompatible":
            strict_rank = 1 if compat["status"] == "compatible" else 0
            wattage = float(psu["specs"].get("wattage", 500) or 500)
            diff = -abs(psu["price"] - target_psu_budget)
            compatible_psus.append((strict_rank, wattage, diff, psu))

    in_budget_psus = [p for p in compatible_psus if p[3]["price"] <= max_psu_budget]
    if in_budget_psus:
        in_budget_psus.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        best_psu = in_budget_psus[0][3]
    elif compatible_psus:
        compatible_psus.sort(key=lambda x: (x[3]["price"], -x[0]))
        best_psu = compatible_psus[0][3]
    else:
        best_psu = min_compatible_build.get("psu") or priced_psus[0]

    selected["psu"] = best_psu
    notes.append(f"Selected {best_psu['name']} providing clean power headroom.")

    # -------------------------------------------------------------------------
    # Stage 7: Case Selection (Clearance for motherboard & GPU)
    # -------------------------------------------------------------------------
    target_case_budget = budget_inr * weights["case"]
    spent_before_case = sum(it["price"] for it in selected.values())
    need_cooler = float(best_cpu["specs"].get("tdp_w", 65) or 65) > 65 or budget_inr >= 60000
    compatible_cases = []
    in_budget_cases = []
    for cs in priced_cases:
        compat = evaluate_component_compatibility(cs, selected)
        if compat["status"] != "incompatible":
            strict_rank = 0 if compat["status"] == "compatible" else 1
            diff = abs(cs["price"] - target_case_budget)
            compatible_cases.append((strict_rank, diff, cs))
            cooler_min_for_cs = (
                _min_compatible_price(priced_coolers, {**selected, "case": cs}, strict=True)
                if (need_cooler and priced_coolers)
                else 0
            )
            if spent_before_case + cs["price"] + cooler_min_for_cs <= budget_inr:
                in_budget_cases.append((strict_rank, diff, cs))
    if in_budget_cases:
        in_budget_cases.sort(key=lambda x: (x[0], x[1]))
        best_case = in_budget_cases[0][2]
    elif compatible_cases:
        compatible_cases.sort(key=lambda x: (x[2]["price"], x[0]))
        best_case = compatible_cases[0][2]
    else:
        best_case = min_compatible_build.get("case") or priced_cases[0]

    selected["case"] = best_case
    notes.append(f"Selected chassis {best_case['name']} accommodating motherboard form factor.")

    # -------------------------------------------------------------------------
    # Stage 8: Cooler Selection (Optional / TDP > 65W or budget headroom)
    # -------------------------------------------------------------------------
    cpu_tdp = float(best_cpu["specs"].get("tdp_w", 65) or 65)
    max_cooler_budget = _max_stage_budget([])
    if cpu_tdp > 65 or budget_inr >= 60000:
        compatible_coolers = []
        for clr in priced_coolers:
            compat = evaluate_component_compatibility(clr, selected)
            if compat["status"] != "incompatible":
                strict_rank = 0 if compat["status"] == "compatible" else 1
                compatible_coolers.append((strict_rank, clr))
        in_budget_coolers = [c for c in compatible_coolers if c[1]["price"] <= max_cooler_budget]
        if in_budget_coolers:
            in_budget_coolers.sort(key=lambda x: (x[0], x[1]["price"]))
            selected["cooler"] = in_budget_coolers[0][1]
            notes.append(f"Selected aftermarket CPU cooler {in_budget_coolers[0][1]['name']}.")
        elif compatible_coolers and cpu_tdp > 65:
            compatible_coolers.sort(key=lambda x: (x[1]["price"], x[0]))
            selected["cooler"] = compatible_coolers[0][1]
            notes.append(f"Selected aftermarket CPU cooler {compatible_coolers[0][1]['name']}.")

    # -------------------------------------------------------------------------
    # Final Validation & Workflow Assembly
    # -------------------------------------------------------------------------
    enriched_components: Dict[str, Dict[str, Any]] = {}
    total_cost = 0

    for cat, item in selected.items():
        enriched = _enrich_component_metadata(item, catalog, perf_service)
        # Fetch alternatives
        enriched["alternatives"] = _find_alternatives(cat, item, selected, catalog, limit=4)
        enriched_components[cat] = enriched
        if enriched["price"]:
            total_cost += enriched["price"]

    if include_extra_storage and (budget_inr - total_cost) > 0:
        avail_extra_budget = budget_inr - total_cost
        primary_storage_id = str((selected.get("storage") or {}).get("component_id") or "")
        storage_candidates = [
            c
            for c in _get_priced_catalog(catalog, "storage")
            if str(c.get("component_id") or "") != primary_storage_id
            and c.get("price") is not None
            and 0 < int(c["price"]) <= avail_extra_budget
        ]
        if storage_candidates:
            extra_item = max(storage_candidates, key=lambda c: int(c["price"]))
            extra_enriched = _enrich_component_metadata(extra_item, catalog, perf_service)
            extra_enriched["subtitle"] = "Extra Storage (Remaining Budget)"
            enriched_components["storage_extra"] = extra_enriched
            total_cost += int(extra_enriched["price"] or 0)
            notes.append(
                f"Included extra storage ({extra_enriched['name']}) using remaining budget."
            )

    if total_cost > budget_inr:
        return {
            "error": True,
            "message": f"Requested budget ₹{budget_inr:,} cannot accommodate a complete compatible {profile['label']} build (minimum valid build totals ₹{total_cost:,}).",
            "nodes": [],
            "edges": [],
            "summary": {
                "total": total_cost,
                "budget": budget_inr,
                "status": "insufficient_budget",
            },
        }

    validation_result = validate_full_build(selected)

    workload_profile = resolve_workload_profile(usage_input)
    workload_score = compute_overall_workload_score(
        enriched_components.get("cpu", {}).get("mlPrediction"),
        enriched_components.get("gpu", {}).get("mlPrediction"),
        workload_profile.name,
    )
    notes.append(workload_score["score_explanation"])

    # Construct React Flow Graph
    nodes, edges = _build_build_workflow_graph(
        usage=profile["label"],
        budget=budget_inr,
        total_cost=total_cost,
        components=enriched_components,
        validation_result=validation_result,
        notes=notes,
    )

    if "storage_extra" in enriched_components:
        extra = enriched_components["storage_extra"]
        extra_node = {
            "id": "n-storage-extra",
            "type": "workflowNode",
            "position": {"x": 0, "y": 0},
            "data": {
                "kind": "component",
                "category": "storage",
                "label": extra["name"],
                "subtitle": extra.get("subtitle", "Extra Storage"),
                "status": "recommended",
                "price": extra["price"],
                "specs": extra.get("specs", {}),
                "seller": extra.get("seller"),
                "sourceUrl": extra.get("sourceUrl"),
                "priceBasis": extra.get("priceBasis"),
                "lifecycleStatus": extra.get("lifecycleStatus"),
                "indianMarketStatus": extra.get("indianMarketStatus"),
                "availability": extra.get("availability"),
            },
        }
        final_idx = next((i for i, n in enumerate(nodes) if n.get("id") == "n-final"), len(nodes))
        nodes.insert(final_idx, extra_node)

    remaining_budget = budget_inr - total_cost
    summary = {
        "total": total_cost,
        "budget": budget_inr,
        "remaining": remaining_budget,
        "supportingReserve": supporting_reserve,
        "budgetUtilizationPct": round(total_cost / budget_inr * 100.0, 1) if budget_inr else 0.0,
        "status": "compatible" if validation_result["status"] == "compatible" and remaining_budget >= -5000 else "warning",
        "validationStatus": validation_result["status"],
        "checksCount": len(validation_result["checks"]),
        "notes": notes,
        "workloadScore": workload_score,
    }

    return {
        "nodes": nodes,
        "edges": edges,
        "summary": summary,
        "components": enriched_components,
        "validation": validation_result,
        "notes": notes,
    }


def _build_build_workflow_graph(
    usage: str,
    budget: int,
    total_cost: int,
    components: Dict[str, Dict[str, Any]],
    validation_result: Dict[str, Any],
    notes: List[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generates horizontal Left-to-Right (LR) workflow graph for Build Mode.
    Visual Hierarchy:
      Level 1 (Left): Build Request
      Level 2 (Next): CPU (primary component)
      Level 3 (Middle): Motherboard, RAM, GPU
      Level 4 (Next): Storage, PSU, Cooler, Case
      Level 5 (Far Right): Final PC Build
    Edges reflect real PC hardware relationships without standalone analysis nodes.
    """
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []

    def add_node(nid: str, data: Dict[str, Any], pos_x: int, pos_y: int):
        nodes.append({
            "id": nid,
            "type": "workflowNode",
            "position": {"x": pos_x, "y": pos_y},
            "data": data,
        })

    def add_edge(
        src: str,
        tgt: str,
        label: str = "",
        color: str = "#94a3b8",
        animated: bool = False,
        dashed: bool = False,
        source_handle: Optional[str] = None,
        target_handle: Optional[str] = None,
        edge_type: str = "default",
    ):
        style = {
            "stroke": color,
            "strokeWidth": 2.5,
        }
        if dashed:
            style["strokeDasharray"] = "5 5"
        edge_data = {
            "id": f"e-{src}-{tgt}",
            "source": src,
            "target": tgt,
            "type": edge_type,
            "animated": animated,
            "style": style,
            "markerEnd": {"type": "arrowclosed", "color": color, "width": 12, "height": 12},
        }
        if source_handle:
            edge_data["sourceHandle"] = source_handle
        if target_handle:
            edge_data["targetHandle"] = target_handle
        if label:
            edge_data["label"] = label
            edge_data["labelStyle"] = {
                "fill": "#e2e8f0",
                "fontSize": 9.5,
                "fontWeight": 500,
                "fontFamily": "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
                "letterSpacing": "0.02em",
            }
            edge_data["labelBgStyle"] = {
                "fill": "#0f172a",
                "fillOpacity": 0.95,
                "stroke": "#334155",
                "strokeWidth": 1,
                "rx": 4,
                "ry": 4,
            }
            edge_data["labelBgPadding"] = [5, 2.5]
            edge_data["labelBgBorderRadius"] = 4
        edges.append(edge_data)

    y_mid = 340
    compat_status = "compatible" if validation_result.get("status") == "compatible" else "warning"

    # Level 1 (Left): Build Request
    add_node(
        "n-req",
        {
            "kind": "requirements",
            "label": "Build Request",
            "subtitle": usage,
            "description": f"Target Budget: ₹{budget:,} · Primary Usage: {usage}",
            "status": "selected",
            "budget": budget,
            "usage": usage,
        },
        50,
        y_mid,
    )

    # Level 2 (Next): CPU as the primary component
    cpu_comp = components.get("cpu")
    if cpu_comp:
        add_node(
            "n-cpu",
            {
                "kind": "component",
                "category": "cpu",
                "label": cpu_comp["name"],
                "subtitle": cpu_comp["brand"],
                "status": "recommended",
                "compatStatus": "compatible",
                "price": cpu_comp["price"],
                "specs": cpu_comp["specs"],
                "componentId": cpu_comp["component_id"],
                "seller": cpu_comp.get("seller"),
                "sourceUrl": cpu_comp.get("sourceUrl"),
                "availability": cpu_comp.get("availability"),
                "priceBasis": cpu_comp.get("priceBasis"),
                "lifecycleStatus": cpu_comp.get("lifecycleStatus"),
                "indianMarketStatus": cpu_comp.get("indianMarketStatus"),
                "marketStatusNote": cpu_comp.get("marketStatusNote"),
                "marketStatusWarning": cpu_comp.get("marketStatusWarning"),
                "empiricalBenchmark": cpu_comp.get("empiricalBenchmark"),
                "mlPrediction": cpu_comp.get("mlPrediction"),
                "alternatives": cpu_comp.get("alternatives", []),
                "reason": cpu_comp.get("reason", f"Primary processor selected for {usage} build."),
            },
            450,
            y_mid,
        )
        # Restrained connection from Build Request to CPU
        add_edge("n-req", "n-cpu", label="Build Target", color="#94a3b8", dashed=True, animated=False)

    # Level 3 (Middle): Motherboard, RAM, GPU
    x_col3 = 850
    col3_cats = {
        "motherboard": 140,
        "ram": 340,
        "gpu": 540,
    }
    for cat, y_pos in col3_cats.items():
        comp = components.get(cat)
        if not comp:
            continue
        add_node(
            f"n-{cat}",
            {
                "kind": "component",
                "category": cat,
                "label": comp["name"],
                "subtitle": comp["brand"],
                "status": "recommended",
                "compatStatus": "compatible",
                "price": comp["price"],
                "specs": comp["specs"],
                "componentId": comp["component_id"],
                "seller": comp.get("seller"),
                "sourceUrl": comp.get("sourceUrl"),
                "availability": comp.get("availability"),
                "priceBasis": comp.get("priceBasis"),
                "lifecycleStatus": comp.get("lifecycleStatus"),
                "indianMarketStatus": comp.get("indianMarketStatus"),
                "marketStatusNote": comp.get("marketStatusNote"),
                "marketStatusWarning": comp.get("marketStatusWarning"),
                "empiricalBenchmark": comp.get("empiricalBenchmark"),
                "mlPrediction": comp.get("mlPrediction"),
                "alternatives": comp.get("alternatives", []),
                "reason": comp.get("reason", f"Selected {cat.upper()} for {usage} profile."),
            },
            x_col3,
            y_pos,
        )

    # Level 4 (Next): Storage, PSU, Cooler, Case
    x_col4 = 1250
    col4_cats = {
        "cooler": 40,
        "storage": 240,
        "psu": 440,
        "case": 640,
    }
    for cat, y_pos in col4_cats.items():
        comp = components.get(cat)
        if not comp:
            continue
        add_node(
            f"n-{cat}",
            {
                "kind": "component",
                "category": cat,
                "label": comp["name"],
                "subtitle": comp["brand"],
                "status": "recommended",
                "compatStatus": "compatible",
                "price": comp["price"],
                "specs": comp["specs"],
                "componentId": comp["component_id"],
                "seller": comp.get("seller"),
                "sourceUrl": comp.get("sourceUrl"),
                "availability": comp.get("availability"),
                "priceBasis": comp.get("priceBasis"),
                "lifecycleStatus": comp.get("lifecycleStatus"),
                "indianMarketStatus": comp.get("indianMarketStatus"),
                "marketStatusNote": comp.get("marketStatusNote"),
                "marketStatusWarning": comp.get("marketStatusWarning"),
                "empiricalBenchmark": comp.get("empiricalBenchmark"),
                "mlPrediction": comp.get("mlPrediction"),
                "alternatives": comp.get("alternatives", []),
                "reason": comp.get("reason", f"Selected {cat.upper()} for {usage} profile."),
            },
            x_col4,
            y_pos,
        )

    # Level 5 (Far Right): Final PC Build
    add_node(
        "n-final",
        {
            "kind": "final",
            "label": "Final PC Build",
            "subtitle": f"₹{total_cost:,} Total",
            "description": f"Verified compatible build. Remaining budget: ₹{budget - total_cost:,}.",
            "status": compat_status,
            "price": total_cost,
        },
        1650,
        y_mid,
    )

    # Meaningful Hardware Relationship Edges (Clean Non-Crossing Professional Layout):
    # 1. CPU <-> Motherboard: socket compatibility
    if "cpu" in components and "motherboard" in components:
        add_edge("n-cpu", "n-motherboard", label="Socket Match", color="#94a3b8")

    # 2. Motherboard <-> Cooler: mounting and thermal interface
    if "motherboard" in components and "cooler" in components:
        add_edge("n-motherboard", "n-cooler", label="Mounting & Thermal", color="#94a3b8")

    # 3. Motherboard <-> RAM: memory compatibility (Clean vertical bus drop)
    if "motherboard" in components and "ram" in components:
        add_edge(
            "n-motherboard",
            "n-ram",
            label="Memory Bus",
            color="#94a3b8",
            source_handle="source-bottom",
            target_handle="target-top",
        )

    # 4. Motherboard <-> GPU: expansion interface
    if "motherboard" in components and "gpu" in components:
        add_edge("n-motherboard", "n-gpu", label="PCIe Interface", color="#94a3b8")

    # 5. Motherboard <-> Storage: storage interface
    if "motherboard" in components and "storage" in components:
        add_edge("n-motherboard", "n-storage", label="M.2 NVMe / SATA", color="#94a3b8")

    # 6. GPU <-> PSU: dedicated power delivery
    if "gpu" in components and "psu" in components:
        add_edge("n-gpu", "n-psu", label="Power Delivery", color="#94a3b8")

    # 7. GPU <-> Case: GPU physical length clearance
    if "gpu" in components and "case" in components:
        add_edge("n-gpu", "n-case", label="GPU Clearance", color="#94a3b8")

    # 8-11. Clean Symmetrical Convergence into Final Build Summary (Column 4 -> Column 5)
    if "cooler" in components:
        add_edge("n-cooler", "n-final", label="Height Clearance", color="#94a3b8")
    if "storage" in components:
        add_edge("n-storage", "n-final", label="Storage Array", color="#94a3b8")
    if "psu" in components:
        add_edge("n-psu", "n-final", label="Power Delivery", color="#94a3b8")
    if "case" in components:
        add_edge("n-case", "n-final", label="Form Factor Fit", color="#94a3b8")

    return nodes, edges


def generate_upgrade_recommendation(
    existing_hardware: Dict[str, Any],
    budget_inr: int,
    goal: str,
    catalog: Optional[CatalogService] = None,
    perf_service: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Executes intelligent upgrade recommendation comparing existing hardware vs upgrade candidates.
    Distinguishes retained components from proposed replacements with empirical and ML deltas.
    """
    if catalog is None:
        catalog = CatalogService.get_instance()
    if perf_service is None:
        perf_service = get_performance_service()

    # Find matching catalog records for existing hardware if possible
    ALL_UPGRADE_CATEGORIES = ["cpu", "gpu", "motherboard", "ram", "storage", "psu", "cooler", "case"]
    existing_resolved: Dict[str, Dict[str, Any]] = {}
    for cat in ALL_UPGRADE_CATEGORIES:
        val = str(existing_hardware.get(cat, "")).strip()
        if not val:
            continue
        # Search production + archived legacy catalog so installed discontinued/legacy baselines stay resolvable
        baseline_df = (
            catalog.get_upgrade_baseline_catalog_df()
            if hasattr(catalog, "get_upgrade_baseline_catalog_df")
            else catalog.df_components
        )
        subset = baseline_df[baseline_df["category"].str.casefold() == cat]
        matched_row = None

        _ram_match = re.search(r"ddr([345])(?![0-9])", val.casefold())
        preferred_ram = f"DDR{_ram_match.group(1)}" if _ram_match else None
        preferred_ram_tok = preferred_ram.casefold() if preferred_ram else None
        preferred_socket = None
        for s in ["AM5", "AM4", "LGA1700", "LGA1200", "LGA1151"]:
            if re.search(rf"(?<![a-z0-9]){re.escape(s.lower())}(?![a-z0-9])", val.casefold()):
                preferred_socket = s
                break

        def _ram_spec_tokens(sp_dict: Dict[str, Any]) -> set[str]:
            return _ram_generation_tokens(sp_dict.get("ram_type") or sp_dict.get("memory_type"))

        platform_ram_toks: set[str] = set()
        if cat == "ram" and not preferred_ram_tok:
            anchor_mb = existing_resolved.get("motherboard")
            anchor_cpu = existing_resolved.get("cpu")
            if anchor_mb:
                platform_ram_toks = _ram_spec_tokens(anchor_mb.get("specs", {}))
            if not platform_ram_toks and anchor_cpu:
                platform_ram_toks = _ram_spec_tokens(anchor_cpu.get("specs", {}))

        def _row_matches_qualifiers(sp_dict: Dict[str, Any], enforce_platform_ram: bool = False) -> bool:
            rt_toks = _ram_spec_tokens(sp_dict)
            if preferred_ram_tok:
                if cat == "cpu":
                    if rt_toks and preferred_ram_tok not in rt_toks:
                        return False
                elif rt_toks != {preferred_ram_tok}:
                    return False
            elif enforce_platform_ram and platform_ram_toks:
                if not (rt_toks and (rt_toks & platform_ram_toks)):
                    return False
            if preferred_socket:
                sock_val = str(sp_dict.get("socket", "")).strip().upper()
                if sock_val != preferred_socket.upper():
                    return False
            return True

        def _score_pass1(enforce_platform_ram: bool) -> Optional[Dict[str, Any]]:
            val_l = val.strip().casefold()
            scored: List[Tuple[int, int, Dict[str, Any]]] = []
            for _, row in subset.iterrows():
                model_l = str(row.get("model", "")).strip().casefold()
                m_str = (str(row.get("brand", "")) + " " + str(row.get("model", ""))).strip().casefold()
                sp = parse_specs(row.get("specs_json", {}))
                if not _row_matches_qualifiers(sp, enforce_platform_ram=enforce_platform_ram):
                    continue
                if val_l == model_l or val_l == m_str:
                    scored.append((0, len(m_str), row.to_dict()))
                elif re.search(rf"(?<![a-z0-9]){re.escape(val_l)}(?![a-z0-9])", m_str):
                    scored.append((1, len(m_str), row.to_dict()))
                elif val_l in m_str:
                    scored.append((2, len(m_str), row.to_dict()))
                elif all(w in m_str for w in val_l.split()):
                    scored.append((3, len(m_str), row.to_dict()))
            if scored:
                scored.sort(key=lambda item: (item[0], item[1]))
                return scored[0][2]
            return None

        # Pass 1: scored match respecting explicit qualifiers and (when unqualified) platform DDR hint
        if platform_ram_toks:
            matched_row = _score_pass1(enforce_platform_ram=True)
        if not matched_row:
            matched_row = _score_pass1(enforce_platform_ram=False)

        # Pass 2: relaxed substring match (still rejecting qualifier conflicts, preferring platform DDR hint)
        if not matched_row:
            matches = subset[
                subset["brand"].str.contains(val, case=False, na=False, regex=False) |
                subset["model"].str.contains(val, case=False, na=False, regex=False)
            ]
            if not matches.empty:
                if platform_ram_toks:
                    for _, r in matches.iterrows():
                        sp = parse_specs(r.get("specs_json", {}))
                        if _row_matches_qualifiers(sp, enforce_platform_ram=True):
                            matched_row = r.to_dict()
                            break
                if not matched_row:
                    for _, r in matches.iterrows():
                        sp = parse_specs(r.get("specs_json", {}))
                        if _row_matches_qualifiers(sp, enforce_platform_ram=False):
                            matched_row = r.to_dict()
                            break

        if matched_row:
            existing_resolved[cat] = _enrich_component_metadata(matched_row, catalog, perf_service)
        else:
            custom_specs: Dict[str, Any] = {}
            if cat == "psu":
                m = re.search(r"(\d{3,4})\s*[wW]", val)
                if m:
                    custom_specs["wattage_w"] = int(m.group(1))
            if cat in ("ram", "motherboard", "cpu") and preferred_ram:
                custom_specs["ram_type"] = preferred_ram
            if cat in ("cpu", "motherboard") and preferred_socket:
                custom_specs["socket"] = preferred_socket
            existing_resolved[cat] = {
                "component_id": f"custom_{cat}",
                "category": cat,
                "name": val,
                "brand": "User Hardware",
                "model": val,
                "specs": custom_specs,
                "price": 0,
                "availability": "installed",
                "empiricalBenchmark": None,
                "mlPrediction": None,
            }

    # Determine primary upgrade target based on goal
    goal_lower = str(goal).casefold()
    upgrade_targets = ["gpu"]
    if "gam" in goal_lower or "fps" in goal_lower or "gpu" in goal_lower or "graphic" in goal_lower:
        upgrade_targets = ["gpu"]
    elif "render" in goal_lower or "video" in goal_lower:
        upgrade_targets = ["gpu", "ram"]
    elif "product" in goal_lower or "program" in goal_lower or "dev" in goal_lower or "multitask" in goal_lower or "cpu" in goal_lower or "processor" in goal_lower:
        upgrade_targets = ["cpu"]
    elif "storage" in goal_lower or "ssd" in goal_lower:
        upgrade_targets = ["storage"]
    elif "ram" in goal_lower or "memory" in goal_lower:
        upgrade_targets = ["ram"]
    else:
        upgrade_targets = ["gpu"]

    proposed_components: Dict[str, Dict[str, Any]] = {}
    total_upgrade_cost = 0
    deltas: Dict[str, Any] = {}
    pre_resolved_dependencies: set = set()
    pre_unresolved_categories: list = []
    ram_unknown_reasons: list = []
    notes: list = []

    # Retain components not being upgraded
    for cat in ALL_UPGRADE_CATEGORIES:
        if cat not in upgrade_targets and cat in existing_resolved:
            ret = dict(existing_resolved[cat])
            ret["_reusable"] = True
            ret["price"] = 0
            ret["availability"] = "installed"
            ret["upgrade_role"] = "retained"
            ret["dependency_reason"] = None
            ret["marketStatusWarning"] = _build_market_status_warning(
                ret.get("lifecycleStatus", "UNKNOWN"),
                ret.get("indianMarketStatus", "UNKNOWN"),
                "installed",
            )
            proposed_components[cat] = ret

    # Select upgrade replacements within budget
    for target_cat in upgrade_targets:
        target_budget = budget_inr / len(upgrade_targets)
        remaining_upgrade_budget = max(0, budget_inr - total_upgrade_cost)
        max_target_budget = (
            min(remaining_upgrade_budget, target_budget * 1.25)
            if len(upgrade_targets) > 1
            else remaining_upgrade_budget
        )
        candidates = _get_priced_catalog(catalog, target_cat)
        best_cand = None

        if target_cat == "gpu":
            scored = []
            for c in candidates:
                if c["price"] <= max_target_budget:
                    pred = perf_service.predict_gpu(c)
                    has_ml = 1 if (pred.get("status") == "available" and pred.get("score")) else 0
                    rel_tier = 1 if pred.get("reliability_status") in ("SUPPORTED", "LIMITED EVIDENCE") else 0
                    sc = pred.get("score") if has_ml else 0.0
                    scored.append((has_ml, rel_tier, sc, c))
            if scored:
                scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
                best_cand = scored[0][3]
            elif candidates:
                best_cand = candidates[0]

            if best_cand:
                enr = _enrich_component_metadata(best_cand, catalog, perf_service)
                enr["_reusable"] = False
                enr["upgrade_role"] = "primary"
                enr["dependency_reason"] = None
                enr["alternatives"] = _find_alternatives(target_cat, best_cand, proposed_components, catalog, limit=4)
                proposed_components[target_cat] = enr
                total_upgrade_cost += enr["price"] or 0

                # Compute performance comparison delta
                ex_gpu = existing_resolved.get("gpu")
                if ex_gpu and ex_gpu.get("mlPrediction") and ex_gpu["mlPrediction"].get("status") == "success" and enr.get("mlPrediction") and enr["mlPrediction"].get("status") == "success":
                    ex_score = ex_gpu["mlPrediction"]["score"]
                    up_score = enr["mlPrediction"]["score"]
                    diff = up_score - ex_score
                    pct = (diff / ex_score * 100.0) if ex_score > 0 else 0.0
                    deltas["gpu"] = {
                        "metric": "3DMark Time Spy Graphics",
                        "baselineScore": ex_score,
                        "upgradeScore": up_score,
                        "absoluteDelta": round(diff, 1),
                        "percentageDelta": round(pct, 1),
                    }

        elif target_cat == "cpu":
            mb = proposed_components.get("motherboard") or existing_resolved.get("motherboard")
            scored_same_socket = []
            scored_all = []

            prefer_intel = "intel" in goal_lower
            prefer_amd = "amd" in goal_lower or "ryzen" in goal_lower

            for c in candidates:
                if c["price"] <= max_target_budget:
                    brand_c = str(c.get("brand", "")).casefold()
                    if prefer_intel and "intel" not in brand_c:
                        continue
                    if prefer_amd and "amd" not in brand_c:
                        continue

                    pred = perf_service.predict_cpu(c)
                    has_ml = 1 if (pred.get("status") == "available" and pred.get("score")) else 0
                    rel_tier = 1 if pred.get("reliability_status") in ("SUPPORTED", "LIMITED EVIDENCE") else 0
                    sc = pred.get("score") if has_ml else 0.0
                    scored_all.append((has_ml, rel_tier, sc, c))

                    if mb:
                        compat = evaluate_component_compatibility(c, {"motherboard": mb})
                        if compat["status"] != "incompatible":
                            scored_same_socket.append((has_ml, rel_tier, sc, c))

            scored_all.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
            scored_same_socket.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)

            mb_socket = str(mb.get("specs", {}).get("socket", "")).upper() if mb else ""
            force_platform_upgrade = (
                (prefer_intel and "AM" in mb_socket) or
                (prefer_amd and "LGA" in mb_socket) or
                ("am5" in goal_lower and "AM5" not in mb_socket) or
                ("lga1700" in goal_lower and "LGA1700" not in mb_socket)
            )

            if scored_same_socket and not force_platform_upgrade:
                best_cand = scored_same_socket[0][3]
            elif scored_all:
                best_cand = scored_all[0][3]
            elif candidates:
                best_cand = candidates[0]

            if best_cand:
                enr = _enrich_component_metadata(best_cand, catalog, perf_service)
                enr["_reusable"] = False
                enr["upgrade_role"] = "primary"
                enr["dependency_reason"] = None
                enr["alternatives"] = _find_alternatives(target_cat, best_cand, proposed_components, catalog, limit=4)
                proposed_components[target_cat] = enr
                total_upgrade_cost += enr["price"] or 0

                # Compute performance comparison delta
                ex_cpu = existing_resolved.get("cpu")
                if ex_cpu and ex_cpu.get("mlPrediction") and ex_cpu["mlPrediction"].get("status") == "success" and enr.get("mlPrediction") and enr["mlPrediction"].get("status") == "success":
                    ex_score = ex_cpu["mlPrediction"]["score"]
                    up_score = enr["mlPrediction"]["score"]
                    diff = up_score - ex_score
                    pct = (diff / ex_score * 100.0) if ex_score > 0 else 0.0
                    deltas["cpu"] = {
                        "metric": "Cinebench R23 Multi-Core",
                        "baselineScore": ex_score,
                        "upgradeScore": up_score,
                        "absoluteDelta": round(diff, 1),
                        "percentageDelta": round(pct, 1),
                    }

        elif target_cat == "ram":
            mb = proposed_components.get("motherboard") or existing_resolved.get("motherboard")
            cpu = proposed_components.get("cpu") or existing_resolved.get("cpu")
            ram_context: Dict[str, Dict[str, Any]] = {}
            if mb:
                ram_context["motherboard"] = mb
            if cpu:
                ram_context["cpu"] = cpu

            all_gen_compatible = []
            in_budget_compatible = []
            unknown_mb_spec = False

            for c in candidates:
                is_ok, is_unknown_mb = _is_ram_compatible_with_system(c, ram_context)
                if is_unknown_mb:
                    unknown_mb_spec = True
                    break
                if is_ok:
                    all_gen_compatible.append(c)
                    if c["price"] <= max_target_budget:
                        in_budget_compatible.append(c)

            best_cand = in_budget_compatible[-1] if in_budget_compatible else None
            if best_cand:
                enr = _enrich_component_metadata(best_cand, catalog, perf_service)
                enr["_reusable"] = False
                enr["upgrade_role"] = "primary"
                enr["dependency_reason"] = None
                enr["alternatives"] = _find_alternatives(target_cat, best_cand, proposed_components, catalog, limit=4)
                proposed_components[target_cat] = enr
                total_upgrade_cost += enr["price"] or 0
            else:
                if target_cat in existing_resolved:
                    ret_ram = dict(existing_resolved[target_cat])
                    ret_ram["_reusable"] = True
                    ret_ram["price"] = 0
                    ret_ram["availability"] = "installed"
                    proposed_components[target_cat] = ret_ram

                if unknown_mb_spec:
                    no_ram_reason = (
                        "Motherboard memory generation specification is missing or ambiguous; "
                        "cannot confirm whether DDR4 or DDR5 RAM is compatible."
                    )
                    ram_unknown_reasons.append(no_ram_reason)
                    if target_cat in proposed_components:
                        proposed_components[target_cat]["upgrade_role"] = "retained"
                        proposed_components[target_cat]["dependency_reason"] = no_ram_reason
                else:
                    mb_rt_label = str(mb.get("specs", {}).get("ram_type", "")).strip() if mb else ""
                    mb_rt_display = mb_rt_label or "motherboard-compatible"
                    if not all_gen_compatible:
                        no_ram_reason = (
                            f"No compatible {mb_rt_display} RAM upgrade candidates exist in catalog "
                            "matching the motherboard and CPU requirements."
                        )
                    else:
                        min_compat_price = min(c["price"] for c in all_gen_compatible)
                        no_ram_reason = (
                            f"No compatible {mb_rt_display} RAM upgrade candidates fit within budget ₹{int(max_target_budget):,} "
                            f"(cheapest compatible {mb_rt_display} kit costs ₹{int(min_compat_price):,})."
                        )
                    if target_cat in proposed_components:
                        proposed_components[target_cat]["upgrade_role"] = "unresolved"
                        proposed_components[target_cat]["dependency_reason"] = no_ram_reason
                    if target_cat not in pre_unresolved_categories:
                        pre_unresolved_categories.append(target_cat)
                    pre_resolved_dependencies.add(target_cat)
                    notes.append(no_ram_reason)

        elif target_cat == "storage":
            candidates_st = [c for c in candidates if c["price"] <= min(remaining_upgrade_budget, target_budget * 1.2 if len(upgrade_targets) > 1 else budget_inr)] or candidates
            best_cand = candidates_st[-1] if candidates_st else None
            if best_cand:
                enr = _enrich_component_metadata(best_cand, catalog, perf_service)
                enr["_reusable"] = False
                enr["upgrade_role"] = "primary"
                enr["dependency_reason"] = None
                enr["alternatives"] = _find_alternatives(target_cat, best_cand, proposed_components, catalog, limit=4)
                proposed_components[target_cat] = enr
                total_upgrade_cost += enr["price"] or 0

    # Bounded Dependency Resolution Loop (Passes 1..3 with cycle detection)
    added_dep_cost, resolved_dependencies, unresolved_categories = _resolve_upgrade_dependencies(
        proposed_components,
        catalog,
        perf_service,
        pre_resolved=pre_resolved_dependencies,
        pre_unresolved=pre_unresolved_categories,
        include_active_roles=False,
    )
    total_upgrade_cost += added_dep_cost

    primary_categories = [cat for cat, c in proposed_components.items() if c.get("upgrade_role") == "primary"]
    dependent_categories = [cat for cat, c in proposed_components.items() if c.get("upgrade_role") == "dependency"]
    retained_categories = [cat for cat, c in proposed_components.items() if c.get("upgrade_role") == "retained"]

    if dependent_categories:
        notes.append(
            f"Added required dependent replacement(s) for {', '.join(c.upper() for c in dependent_categories)} "
            "to satisfy hardware compatibility and system power requirements."
        )

    remaining_budget = budget_inr - total_upgrade_cost
    if remaining_budget < 0:
        notes.append(
            f"Plan exceeds budget by ₹{abs(remaining_budget):,}. All required dependencies were retained "
            "for hardware safety and operational stability."
        )

    if unresolved_categories:
        unresolved_msg = (
            f"Hardware incompatibility could not be resolved for {', '.join(c.upper() for c in unresolved_categories)} "
            "due to lack of matching parts in catalog."
        )
        if unresolved_msg not in notes:
            notes.append(unresolved_msg)

    for r_note in ram_unknown_reasons:
        if r_note not in notes:
            notes.append(r_note)

    validation = validate_full_build(proposed_components)

    has_unknown_ram_gen = bool(ram_unknown_reasons) or any(
        chk.get("status") == "unknown" and "Memory Generation" in chk.get("pair", "")
        for chk in validation.get("checks", [])
    )

    overall_status = "compatible"
    if validation["status"] == "incompatible" or unresolved_categories:
        overall_status = "incompatible"
    elif remaining_budget < 0 or validation["status"] == "warning" or any(c.get("upgrade_role") == "warning" for c in proposed_components.values()):
        overall_status = "warning"
    elif has_unknown_ram_gen:
        overall_status = "unknown"

    nodes, edges = _build_upgrade_workflow_graph(
        existing=existing_resolved,
        proposed=proposed_components,
        budget=budget_inr,
        upgrade_cost=total_upgrade_cost,
        goal=goal,
        deltas=deltas,
        validation=validation,
    )

    workload_profile = resolve_workload_profile(goal)
    workload_comparison = compute_upgrade_workload_comparison(
        current_cpu_pred=existing_resolved.get("cpu", {}).get("mlPrediction"),
        current_gpu_pred=existing_resolved.get("gpu", {}).get("mlPrediction"),
        recommended_cpu_pred=proposed_components.get("cpu", {}).get("mlPrediction"),
        recommended_gpu_pred=proposed_components.get("gpu", {}).get("mlPrediction"),
        workload_name=workload_profile.name,
    )

    summary = {
        "total": total_upgrade_cost,
        "budget": budget_inr,
        "remaining": remaining_budget,
        "goal": goal,
        "status": overall_status,
        "validationStatus": validation["status"],
        "upgradedCategories": primary_categories + dependent_categories,
        "primaryCategories": primary_categories,
        "dependentCategories": dependent_categories,
        "retainedCategories": retained_categories,
        "unresolvedCategories": unresolved_categories,
        "noCompatibleUpgrade": bool(unresolved_categories and not (primary_categories or dependent_categories)),
        "upgradeRoles": {cat: c.get("upgrade_role") for cat, c in proposed_components.items()},
        "deltas": deltas,
        "workloadComparison": workload_comparison,
        "workloadScore": workload_comparison["recommended"],
        "notes": notes,
    }

    return {
        "nodes": nodes,
        "edges": edges,
        "summary": summary,
        "existing": existing_resolved,
        "proposed": proposed_components,
        "deltas": deltas,
        "validation": validation,
    }


def _build_upgrade_workflow_graph(
    existing: Dict[str, Dict[str, Any]],
    proposed: Dict[str, Dict[str, Any]],
    budget: int,
    upgrade_cost: int,
    goal: str,
    deltas: Dict[str, Any],
    validation: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generates horizontal Left-to-Right (LR) workflow graph for Upgrade Mode.
    Visual Hierarchy:
      Level 1 (Left): Existing PC Configuration
      Level 2 (Next): CPU (if present)
      Level 3 (Middle): Motherboard, RAM, GPU
      Level 4 (Next): Storage, PSU, Cooler, Case
      Level 5 (Far Right): Final Upgrade Plan
    Distinguishes retained components (reusable) from proposed replacements (recommended).
    Internal analysis operations are removed as large standalone nodes.
    """
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []

    def add_node(nid: str, data: Dict[str, Any], pos_x: int, pos_y: int):
        nodes.append({
            "id": nid,
            "type": "workflowNode",
            "position": {"x": pos_x, "y": pos_y},
            "data": data,
        })

    def add_edge(
        src: str,
        tgt: str,
        label: str = "",
        color: str = "#94a3b8",
        animated: bool = False,
        dashed: bool = False,
        source_handle: Optional[str] = None,
        target_handle: Optional[str] = None,
        edge_type: str = "default",
    ):
        style = {
            "stroke": color,
            "strokeWidth": 2.5,
        }
        if dashed:
            style["strokeDasharray"] = "5 5"
        edge_data = {
            "id": f"e-{src}-{tgt}",
            "source": src,
            "target": tgt,
            "type": edge_type,
            "animated": animated,
            "style": style,
            "markerEnd": {"type": "arrowclosed", "color": color, "width": 12, "height": 12},
        }
        if source_handle:
            edge_data["sourceHandle"] = source_handle
        if target_handle:
            edge_data["targetHandle"] = target_handle
        if label:
            edge_data["label"] = label
            edge_data["labelStyle"] = {
                "fill": "#e2e8f0",
                "fontSize": 9.5,
                "fontWeight": 500,
                "fontFamily": "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
                "letterSpacing": "0.02em",
            }
            edge_data["labelBgStyle"] = {
                "fill": "#0f172a",
                "fillOpacity": 0.95,
                "stroke": "#334155",
                "strokeWidth": 1,
                "rx": 4,
                "ry": 4,
            }
            edge_data["labelBgPadding"] = [5, 2.5]
            edge_data["labelBgBorderRadius"] = 4
        edges.append(edge_data)

    y_mid = 340
    v_status = validation.get("status")
    if v_status == "incompatible":
        compat_status = "incompatible"
    elif v_status == "unknown" and any(
        chk.get("status") == "unknown" and "Memory Generation" in chk.get("pair", "")
        for chk in validation.get("checks", [])
    ):
        compat_status = "unknown"
    elif v_status == "compatible":
        compat_status = "compatible"
    else:
        compat_status = "warning"

    # Level 1 (Left): Existing PC Configuration
    add_node(
        "n-existing",
        {
            "kind": "existing",
            "label": "Existing PC Configuration",
            "subtitle": f"{len(existing)} components entered",
            "description": f"Baseline system configuration. Upgrade Goal: {goal}.",
            "status": "existing",
            "specs": {cat: comp.get("name", "Installed") for cat, comp in existing.items()},
        },
        50,
        y_mid,
    )

    # Component layout positions in horizontal hierarchy
    # Level 2 (Next): CPU
    # Level 3 (Middle): Motherboard, RAM, GPU
    # Level 4 (Next): Cooler, Storage, PSU, Case
    cat_positions = {
        "cpu": (450, y_mid),
        "motherboard": (850, 140),
        "ram": (850, 340),
        "gpu": (850, 540),
        "cooler": (1250, 40),
        "storage": (1250, 240),
        "psu": (1250, 440),
        "case": (1250, 640),
    }

    prop_ids = []
    for cat, pos in cat_positions.items():
        comp = proposed.get(cat)
        if not comp:
            continue
        nid = f"n-{cat}"
        prop_ids.append(nid)
        is_reusable = comp.get("_reusable", False)
        role = comp.get("upgrade_role", "retained" if is_reusable else "primary")
        dep_reason = comp.get("dependency_reason")

        if role == "dependency":
            status_val = "dependency"
            subtitle_val = "Required Dependency"
        elif role == "primary":
            status_val = "recommended"
            subtitle_val = "Primary Upgrade"
        elif role == "unresolved":
            status_val = "warning"
            subtitle_val = "Unresolved Incompatibility"
        else:
            status_val = "reusable"
            subtitle_val = "Retained Component"

        price_val = 0 if is_reusable else (comp.get("price") or 0)
        ex_item = existing.get(cat, {})
        baseline_name = ex_item.get("name") if isinstance(ex_item, dict) else None

        if role == "dependency":
            reason_text = dep_reason or f"Required replacement for {goal} compatibility."
        elif role == "primary":
            reason_text = f"Selected primary upgrade replacement for {goal}."
        elif role == "unresolved":
            reason_text = dep_reason or "Hardware incompatibility could not be resolved."
        else:
            reason_text = "Retained from current configuration."

        add_node(
            nid,
            {
                "kind": "component",
                "category": cat,
                "label": comp.get("name", cat.upper()),
                "subtitle": subtitle_val,
                "status": status_val,
                "compatStatus": "compatible" if role != "unresolved" else "incompatible",
                "upgrade_role": role,
                "dependency_reason": dep_reason,
                "baseline_name": baseline_name,
                "price": price_val,
                "specs": comp.get("specs", {}),
                "componentId": comp.get("component_id"),
                "seller": comp.get("seller"),
                "sourceUrl": comp.get("sourceUrl"),
                "availability": comp.get("availability"),
                "priceBasis": comp.get("priceBasis"),
                "lifecycleStatus": comp.get("lifecycleStatus"),
                "indianMarketStatus": comp.get("indianMarketStatus"),
                "marketStatusNote": comp.get("marketStatusNote"),
                "marketStatusWarning": comp.get("marketStatusWarning"),
                "empiricalBenchmark": comp.get("empiricalBenchmark"),
                "mlPrediction": comp.get("mlPrediction"),
                "alternatives": comp.get("alternatives", []),
                "reason": reason_text,
            },
            pos[0],
            pos[1],
        )

    # Level 5 (Far Right): Final Upgrade Plan
    remaining = budget - upgrade_cost
    final_subtitle = f"₹{upgrade_cost:,} Total Cost"
    if remaining < 0:
        final_desc = f"Target: {goal}. Exceeds budget by ₹{abs(remaining):,}. Dependencies retained for safety."
        if compat_status != "incompatible":
            compat_status = "warning"
    else:
        final_desc = f"Target: {goal}. Remaining budget: ₹{remaining:,}."

    add_node(
        "n-final",
        {
            "kind": "final",
            "label": "Final Upgrade Plan",
            "subtitle": final_subtitle,
            "description": final_desc,
            "status": compat_status,
            "price": upgrade_cost,
        },
        1650,
        y_mid,
    )

    # Edges in Upgrade Mode (Clean Non-Crossing Professional Layout):
    # 1. Contextual edge from Existing Configuration to primary components
    if "cpu" in proposed:
        add_edge("n-existing", "n-cpu", label="Baseline Anchor", color="#94a3b8", dashed=True, animated=False)
    elif "motherboard" in proposed:
        add_edge("n-existing", "n-motherboard", label="Baseline Anchor", color="#94a3b8", dashed=True, animated=False)
    elif "gpu" in proposed:
        add_edge("n-existing", "n-gpu", label="Baseline Anchor", color="#94a3b8", dashed=True, animated=False)

    # 2. Hardware relationships among proposed components
    if "cpu" in proposed and "motherboard" in proposed:
        add_edge("n-cpu", "n-motherboard", label="Socket Match", color="#94a3b8")
    if "motherboard" in proposed and "cooler" in proposed:
        add_edge("n-motherboard", "n-cooler", label="Mounting & Thermal", color="#94a3b8")
    elif "cpu" in proposed and "cooler" in proposed:
        add_edge("n-cpu", "n-cooler", label="Mounting & Thermal", color="#94a3b8")
    if "motherboard" in proposed and "ram" in proposed:
        add_edge(
            "n-motherboard",
            "n-ram",
            label="Memory Bus",
            color="#94a3b8",
            source_handle="source-bottom",
            target_handle="target-top",
        )
    if "motherboard" in proposed and "gpu" in proposed:
        add_edge("n-motherboard", "n-gpu", label="PCIe Interface", color="#94a3b8")
    if "motherboard" in proposed and "storage" in proposed:
        add_edge("n-motherboard", "n-storage", label="M.2 NVMe / SATA", color="#94a3b8")
    if "gpu" in proposed and "psu" in proposed:
        add_edge("n-gpu", "n-psu", label="Power Delivery", color="#94a3b8")
    if "gpu" in proposed and "case" in proposed:
        add_edge("n-gpu", "n-case", label="GPU Clearance", color="#94a3b8")

    # If CPU and GPU exist without motherboard
    if "cpu" in proposed and "gpu" in proposed and "motherboard" not in proposed:
        add_edge("n-cpu", "n-gpu", label="PCIe Interface", color="#94a3b8")

    # 3. Clean Symmetrical Convergence into Final Upgrade Plan (Column 4 -> Column 5)
    connected_to_final = False
    if "cooler" in proposed:
        add_edge("n-cooler", "n-final", label="Height Clearance", color="#94a3b8")
        connected_to_final = True
    if "storage" in proposed:
        add_edge("n-storage", "n-final", label="Storage Array", color="#94a3b8")
        connected_to_final = True
    if "psu" in proposed:
        add_edge("n-psu", "n-final", label="Power Delivery", color="#94a3b8")
        connected_to_final = True
    if "case" in proposed:
        add_edge("n-case", "n-final", label="Form Factor Fit", color="#94a3b8")
        connected_to_final = True

    if not connected_to_final:
        if "gpu" in proposed:
            add_edge("n-gpu", "n-final", label="PCIe Interface", color="#94a3b8")
        elif "ram" in proposed:
            add_edge("n-ram", "n-final", label="Memory Bus", color="#94a3b8")
        elif prop_ids:
            add_edge(prop_ids[-1], "n-final", label="Upgrade Path", color="#94a3b8")

    return nodes, edges


def replace_component_in_workflow(
    workflow_state: Dict[str, Any],
    category: str,
    new_component_id: str,
    catalog: Optional[CatalogService] = None,
    perf_service: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Handles dynamic replacement of a component on the workflow canvas:
    - Replaces component
    - Re-evaluates compatibility across the entire configuration
    - Re-computes budget and ML estimates
    - Updates affected workflow nodes and edges
    """
    if catalog is None:
        catalog = CatalogService.get_instance()
    if perf_service is None:
        perf_service = get_performance_service()

    comp_record = catalog.get_component(new_component_id)
    if not comp_record:
        raise ValueError(f"Component ID '{new_component_id}' not found in catalog.")

    ms = catalog.get_market_status(new_component_id)
    if ms.get("lifecycle_status") == "DISCONTINUED":
        raise ValueError(
            f"Component '{new_component_id}' is DISCONTINUED and cannot be selected for manual replacement."
        )
    if not catalog.has_valid_price(new_component_id):
        raise ValueError(
            f"Component '{new_component_id}' has no valid INR price observation and cannot be selected for manual replacement."
        )

    # Reconstitute components dictionary
    components = dict(workflow_state.get("components") or {})
    enriched_new = _enrich_component_metadata(comp_record, catalog, perf_service)

    components[category] = enriched_new

    mode = workflow_state.get("mode", "build")
    if mode == "build":
        # Recalculate total for full build
        total_cost = sum(c.get("price", 0) or 0 for c in components.values())
        budget = workflow_state.get("summary", {}).get("budget", total_cost)
        validation = validate_full_build(components)

        usage = workflow_state.get("inputs", {}).get("usage", "General Purpose")
        workload_profile = resolve_workload_profile(usage)
        workload_score = compute_overall_workload_score(
            components.get("cpu", {}).get("mlPrediction"),
            components.get("gpu", {}).get("mlPrediction"),
            workload_profile.name,
        )
        nodes, edges = _build_build_workflow_graph(
            usage=usage,
            budget=budget,
            total_cost=total_cost,
            components=components,
            validation_result=validation,
            notes=[f"Updated {category.upper()} to {enriched_new['name']}.", workload_score["score_explanation"]],
        )
        summary = {
            "total": total_cost,
            "budget": budget,
            "remaining": budget - total_cost,
            "status": "compatible" if validation["status"] == "compatible" else "incompatible",
            "validationStatus": validation["status"],
            "checksCount": len(validation["checks"]),
            "notes": [f"Swapped {category.upper()} to {enriched_new['name']}.", workload_score["score_explanation"]],
            "workloadScore": workload_score,
        }
    else:
        # Upgrade mode
        existing = workflow_state.get("existing") or {}
        goal = workflow_state.get("inputs", {}).get("goal", "Performance")
        deltas = workflow_state.get("deltas") or {}
        budget = workflow_state.get("summary", {}).get("budget", 0)

        # Swapped component is an active replacement
        components[category]["_reusable"] = False
        if components[category].get("upgrade_role") != "dependency":
            components[category]["upgrade_role"] = "primary"
        components[category]["dependency_reason"] = None

        # Re-run bounded dependency resolution loop on remaining components
        _, resolved_dependencies, rep_unresolved = _resolve_upgrade_dependencies(
            components,
            catalog,
            perf_service,
            exclude_cat=category,
            include_active_roles=True,
        )

        validation = validate_full_build(components)
        total_cost = sum(c.get("price", 0) or 0 for c in components.values() if not c.get("_reusable", False))

        # Recompute ML performance delta if CPU or GPU was manually replaced in Upgrade Mode
        if category in ("cpu", "gpu"):
            ex_item = existing.get(category)
            new_item = components.get(category, {})
            if (
                isinstance(ex_item, dict)
                and isinstance(ex_item.get("mlPrediction"), dict)
                and ex_item["mlPrediction"].get("status") == "success"
                and isinstance(new_item.get("mlPrediction"), dict)
                and new_item["mlPrediction"].get("status") == "success"
            ):
                ex_score = ex_item["mlPrediction"]["score"]
                up_score = new_item["mlPrediction"]["score"]
                diff = up_score - ex_score
                pct = (diff / ex_score * 100.0) if ex_score > 0 else 0.0
                deltas[category] = {
                    "metric": "Cinebench R23 Multi-Core" if category == "cpu" else "3DMark Time Spy Graphics",
                    "baselineScore": ex_score,
                    "upgradeScore": up_score,
                    "absoluteDelta": round(diff, 1),
                    "percentageDelta": round(pct, 1),
                }

        nodes, edges = _build_upgrade_workflow_graph(
            existing=existing,
            proposed=components,
            budget=budget,
            upgrade_cost=total_cost,
            goal=goal,
            deltas=deltas,
            validation=validation,
        )

        primary_cats = [cat for cat, c in components.items() if c.get("upgrade_role") == "primary"]
        dep_cats = [cat for cat, c in components.items() if c.get("upgrade_role") == "dependency"]
        ret_cats = [cat for cat, c in components.items() if c.get("upgrade_role") == "retained"]

        workload_profile = resolve_workload_profile(goal)
        workload_comparison = compute_upgrade_workload_comparison(
            current_cpu_pred=existing.get("cpu", {}).get("mlPrediction"),
            current_gpu_pred=existing.get("gpu", {}).get("mlPrediction"),
            recommended_cpu_pred=components.get("cpu", {}).get("mlPrediction"),
            recommended_gpu_pred=components.get("gpu", {}).get("mlPrediction"),
            workload_name=workload_profile.name,
        )

        has_unknown_ram_gen = any(
            chk.get("status") == "unknown" and "Memory Generation" in chk.get("pair", "")
            for chk in validation.get("checks", [])
        )
        rep_status = "compatible"
        if validation["status"] == "incompatible" or rep_unresolved:
            rep_status = "incompatible"
        elif (budget - total_cost) < 0 or validation["status"] == "warning":
            rep_status = "warning"
        elif has_unknown_ram_gen:
            rep_status = "unknown"

        summary = {
            "total": total_cost,
            "budget": budget,
            "remaining": budget - total_cost,
            "status": rep_status,
            "validationStatus": validation["status"],
            "checksCount": len(validation["checks"]),
            "upgradedCategories": primary_cats + dep_cats,
            "primaryCategories": primary_cats,
            "dependentCategories": dep_cats,
            "retainedCategories": ret_cats,
            "unresolvedCategories": rep_unresolved,
            "upgradeRoles": {cat: c.get("upgrade_role") for cat, c in components.items()},
            "deltas": deltas,
            "workloadComparison": workload_comparison,
            "workloadScore": workload_comparison["recommended"],
            "notes": [f"Swapped {category.upper()} to {enriched_new['name']}."],
        }

    result_payload = {
        "nodes": nodes,
        "edges": edges,
        "summary": summary,
        "components": components,
        "validation": validation,
    }
    if mode != "build":
        result_payload["deltas"] = deltas
    return result_payload
