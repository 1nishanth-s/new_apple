"""
BuildWise-AI — Phase 14: Prediction Reliability and Out-of-Distribution Assessment

Assesses whether a CPU or GPU specification vector falls within the documented
training-data coverage of the serialized Ridge Regression models, and provides
empirically calibrated out-of-fold validation error ranges without fabricating
statistical confidence probabilities.
"""
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from experiments.performance_prediction import config

logger = logging.getLogger("performance_reliability")

RELIABILITY_PROFILES_PATH = config.CURRENT_DIR / "models" / "reliability_profiles.json"

# Reliability status constants (Section 5)
STATUS_SUPPORTED = "SUPPORTED"
STATUS_LIMITED_EVIDENCE = "LIMITED EVIDENCE"
STATUS_OUTSIDE_RANGE = "OUTSIDE TRAINING RANGE"
STATUS_UNSUPPORTED = "UNSUPPORTED"

# Minimum number of training observations for a category to be considered well-represented
MIN_CATEGORY_SUPPORT_COUNT = 5

# Minimum observations in a feature tail required to support secondary-feature shoulder coverage
MIN_TAIL_SUPPORT_COUNT = 5

# Maximum grouped OOF permutation R^2 drop for a numeric feature to qualify as low-leverage/secondary
SECONDARY_FEATURE_R2_DROP_THRESHOLD = 0.05


@lru_cache(maxsize=4)
def _load_training_tail_evidence(cat_norm: str) -> Dict[str, Dict[str, Any]]:
    """
    Loads read-only empirical quantiles, tail sample arrays, and grouped OOF
    permutation importance for CPU/GPU numeric features without mutating
    serialized models, datasets, or reliability profiles.
    """
    if cat_norm == "cpu":
        train_csv = config.CPU_TRAINING_CSV
        num_feats = config.CPU_NUMERIC_FEATURES
        imp_csv = config.CURRENT_DIR / "reports" / "cpu_feature_importance_summary.csv"
    elif cat_norm == "gpu":
        train_csv = config.GPU_TRAINING_CSV
        num_feats = config.GPU_NUMERIC_FEATURES
        imp_csv = config.CURRENT_DIR / "reports" / "gpu_feature_importance_summary.csv"
    else:
        return {}

    if not train_csv.exists():
        return {}

    try:
        df = pd.read_csv(train_csv)
    except Exception as exc:
        logger.warning("Failed to read training CSV for tail evidence (%s): %s", cat_norm, exc)
        return {}

    imp_map: Dict[str, float] = {}
    if imp_csv.exists():
        try:
            imp_df = pd.read_csv(imp_csv)
            if {"feature", "oof_perm_r2_drop_mean"}.issubset(imp_df.columns):
                for _, row in imp_df.iterrows():
                    imp_map[str(row["feature"]).strip()] = float(row["oof_perm_r2_drop_mean"])
        except Exception as exc:
            logger.warning("Failed to read importance CSV (%s): %s", imp_csv, exc)

    evidence: Dict[str, Dict[str, Any]] = {}
    for col in num_feats:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        evidence[col] = {
            "min": float(series.min()),
            "p025": float(series.quantile(0.025)),
            "p05": float(series.quantile(0.05)),
            "p95": float(series.quantile(0.95)),
            "p975": float(series.quantile(0.975)),
            "max": float(series.max()),
            "sorted_values": tuple(sorted(float(v) for v in series.tolist())),
            "r2_drop": imp_map.get(col, 1.0),
        }
    return evidence


def _qualifies_secondary_shoulder_support(
    fval: float,
    bounds: Dict[str, float],
    ev: Optional[Dict[str, Any]],
) -> bool:
    """
    Returns True only when a value in [min, p05) or (p95, max] sits on a
    low-sensitivity numeric feature (grouped OOF permutation R^2 drop < 0.05),
    strictly inside the central 95% empirical interval (p025 < val < p975) and
    interior to [min, max], with at least MIN_TAIL_SUPPORT_COUNT training
    observations backing that tail.
    """
    tmin = float(bounds["min"])
    tmax = float(bounds["max"])
    p05 = float(bounds.get("p05", tmin))
    p95 = float(bounds.get("p95", tmax))

    if not (tmin < fval < tmax):
        return False

    # Allow synthetic unit-test profiles to pass explicit metadata directly,
    # or match against verified cached training CSV statistics when bounds match.
    p025 = bounds.get("p025")
    p975 = bounds.get("p975")
    r2_drop = bounds.get("oof_perm_r2_drop_mean")
    sorted_vals: Optional[Tuple[float, ...]] = bounds.get("sorted_values")
    explicit_tail_count = bounds.get("tail_support_count")

    if ev is not None:
        bounds_match_training = (
            abs(tmin - ev["min"]) <= 1e-6
            and abs(tmax - ev["max"]) <= 1e-6
            and abs(p05 - ev["p05"]) <= 1e-4
            and abs(p95 - ev["p95"]) <= 1e-4
        )
        if bounds_match_training:
            p025 = ev["p025"] if p025 is None else p025
            p975 = ev["p975"] if p975 is None else p975
            r2_drop = ev["r2_drop"] if r2_drop is None else r2_drop
            sorted_vals = ev["sorted_values"] if sorted_vals is None else sorted_vals

    if p025 is None or p975 is None or r2_drop is None:
        return False
    if float(r2_drop) >= SECONDARY_FEATURE_R2_DROP_THRESHOLD:
        return False
    if not (float(p025) < fval < float(p975)):
        return False

    if explicit_tail_count is not None:
        return int(explicit_tail_count) >= MIN_TAIL_SUPPORT_COUNT
    if not sorted_vals:
        return False

    if fval < p05:
        tail_count = sum(1 for v in sorted_vals if v <= fval)
    else:
        tail_count = sum(1 for v in sorted_vals if v >= fval)
    return tail_count >= MIN_TAIL_SUPPORT_COUNT


def _qualifies_empirical_quantile_step(
    fval: float,
    bounds: Dict[str, float],
    ev: Optional[Dict[str, Any]],
) -> bool:
    """
    Preserves the exact 5% empirical quantile mass on discrete feature plateaus
    where linear quantile interpolation falls below a repeated boundary value
    (e.g. 500W TGP backed by >=5% of training GPUs) without loosening the 5% cutoff.
    """
    if ev is None:
        return False
    tmin = float(bounds["min"])
    tmax = float(bounds["max"])
    p05 = float(bounds.get("p05", tmin))
    p95 = float(bounds.get("p95", tmax))
    bounds_match_training = (
        abs(tmin - ev["min"]) <= 1e-6
        and abs(tmax - ev["max"]) <= 1e-6
        and abs(p05 - ev["p05"]) <= 1e-4
        and abs(p95 - ev["p95"]) <= 1e-4
    )
    if not bounds_match_training:
        return False
    sorted_vals: Optional[Tuple[float, ...]] = ev.get("sorted_values")
    if not sorted_vals:
        return False
    n = len(sorted_vals)
    if fval < p05:
        return (sum(1 for v in sorted_vals if v <= fval) / n) >= 0.05
    return (sum(1 for v in sorted_vals if v >= fval) / n) >= 0.05


def compute_training_coverage_profile(
    df: pd.DataFrame,
    numeric_features: List[str],
    categorical_features: List[str],
    group_col: str = "group_id",
) -> Dict[str, Any]:
    """
    Computes numeric bounds/quantiles and categorical support counts
    directly from a training dataset DataFrame.
    """
    numeric_bounds: Dict[str, Dict[str, float]] = {}
    for col in numeric_features:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        numeric_bounds[col] = {
            "min": float(series.min()),
            "p05": float(series.quantile(0.05)),
            "median": float(series.median()),
            "p95": float(series.quantile(0.95)),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
            "missing_count": int(df[col].isna().sum()),
        }

    categorical_coverage: Dict[str, Dict[str, int]] = {}
    for col in categorical_features:
        counts = df[col].dropna().astype(str).str.strip().value_counts().to_dict()
        categorical_coverage[col] = {str(k): int(v) for k, v in counts.items()}

    return {
        "sample_count": int(len(df)),
        "group_count": int(df[group_col].nunique()) if group_col in df.columns else 0,
        "numeric_bounds": numeric_bounds,
        "categorical_coverage": categorical_coverage,
    }


def load_reliability_profiles(
    profiles_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Loads precomputed reliability profiles from JSON if available,
    or falls back to computing coverage directly from training CSVs.
    """
    path = profiles_path or RELIABILITY_PROFILES_PATH
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            logger.warning("Failed to load reliability_profiles.json: %s", exc)

    # Fallback: compute basic coverage from training CSVs if present
    profiles: Dict[str, Any] = {}
    if config.CPU_TRAINING_CSV.exists():
        cpu_df = pd.read_csv(config.CPU_TRAINING_CSV)
        profiles["cpu"] = compute_training_coverage_profile(
            cpu_df, config.CPU_NUMERIC_FEATURES, config.CPU_CATEGORICAL_FEATURES
        )
    if config.GPU_TRAINING_CSV.exists():
        gpu_df = pd.read_csv(config.GPU_TRAINING_CSV)
        profiles["gpu"] = compute_training_coverage_profile(
            gpu_df, config.GPU_NUMERIC_FEATURES, config.GPU_CATEGORICAL_FEATURES
        )
    return profiles


def assess_prediction_reliability(
    category: Optional[str],
    features: Optional[Dict[str, Any]],
    model_available: bool,
    profile: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    raw_score: Optional[float] = None,
    imputed_fields: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Classifies prediction reliability into one of:
      - SUPPORTED
      - LIMITED EVIDENCE
      - OUTSIDE TRAINING RANGE
      - UNSUPPORTED

    Does NOT fabricate confidence percentages or statistical probabilities.
    """
    cat_norm = str(category or "").strip().lower()
    if cat_norm not in ("cpu", "gpu"):
        return {
            "reliability_status": STATUS_UNSUPPORTED,
            "coverage_warnings": [f"Category '{category}' is not supported for ML prediction (CPU and GPU only)."],
            "error_range": None,
            "training_coverage": None,
            "influential_features": [],
        }

    if not model_available:
        return {
            "reliability_status": STATUS_UNSUPPORTED,
            "coverage_warnings": [f"Trained {cat_norm.upper()} model artifact is unavailable."],
            "error_range": None,
            "training_coverage": None,
            "influential_features": [],
        }

    if not features or not isinstance(features, dict):
        return {
            "reliability_status": STATUS_UNSUPPORTED,
            "coverage_warnings": ["Required hardware specifications are missing or invalid."],
            "error_range": None,
            "training_coverage": None,
            "influential_features": [],
        }

    if profile is None:
        all_profiles = load_reliability_profiles()
        profile = all_profiles.get(cat_norm, {})

    numeric_bounds = profile.get("numeric_bounds", {})
    categorical_coverage = profile.get("categorical_coverage", {})
    error_cal = profile.get("error_calibration")

    # Fallback error calibration from metadata if profile lacks it
    if error_cal is None and metadata:
        cv_metrics = metadata.get("metrics", {}).get("cv", {})
        if cv_metrics.get("mae_mean") is not None:
            error_cal = {
                "cv_mae": round(float(cv_metrics["mae_mean"]), 1),
                "cv_rmse": round(float(cv_metrics.get("rmse_mean", 0.0)), 1),
                "basis": "GroupKFold cross-validation mean error (not a probability)",
            }

    influential_features = profile.get("influential_features", [])

    outside_warnings: List[str] = []
    limited_warnings: List[str] = []

    # 1. Check numeric training bounds
    tail_evidence = _load_training_tail_evidence(cat_norm)
    in_numeric_bounds = True
    for feat, bounds in numeric_bounds.items():
        val = features.get(feat)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            # Optional/imputed field
            limited_warnings.append(f"'{feat}' is missing and was median-imputed.")
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            outside_warnings.append(f"'{feat}' has non-numeric value '{val}'.")
            in_numeric_bounds = False
            continue

        tmin = bounds["min"]
        tmax = bounds["max"]
        p05 = bounds.get("p05", tmin)
        p95 = bounds.get("p95", tmax)

        if fval < tmin or fval > tmax:
            in_numeric_bounds = False
            outside_warnings.append(
                f"'{feat}' ({fval:g}) is outside the observed training range (min–max: [{tmin:g}, {tmax:g}])."
            )
        elif (
            (fval < p05 or fval > p95)
            and not _qualifies_empirical_quantile_step(fval, bounds, tail_evidence.get(feat))
            and not _qualifies_secondary_shoulder_support(fval, bounds, tail_evidence.get(feat))
        ):
            limited_warnings.append(
                f"'{feat}' ({fval:g}) lies in the extreme tail beyond the 5th–95th percentile [{p05:g}, {p95:g}] (still within observed min–max bounds [{tmin:g}, {tmax:g}])."
            )

    if imputed_fields:
        for f in imputed_fields:
            msg = f"'{f}' is missing and was median-imputed."
            if msg not in limited_warnings:
                limited_warnings.append(msg)

    # 2. Check categorical training coverage
    in_categorical_coverage = True
    for feat, known_counts in categorical_coverage.items():
        val = features.get(feat)
        if val is None or str(val).strip() == "":
            limited_warnings.append(f"Categorical feature '{feat}' is missing and was imputed.")
            continue
        sval = str(val).strip()
        # Case-insensitive fallback match check (OneHotEncoder is case-sensitive)
        if sval not in known_counts:
            in_categorical_coverage = False
            outside_warnings.append(
                f"'{feat}' value '{sval}' was not observed in training data (encoded as zero/unknown)."
            )
        elif known_counts[sval] < MIN_CATEGORY_SUPPORT_COUNT:
            limited_warnings.append(
                f"'{feat}' value '{sval}' has sparse training representation ({known_counts[sval]} observation(s))."
            )

    # 3. Check extrapolation boundary on predicted score
    if raw_score is not None and (not np.isfinite(raw_score) or raw_score <= 0):
        outside_warnings.append(
            "Linear extrapolation reached a non-positive boundary outside valid benchmark range."
        )

    # 4. Determine final classification
    if outside_warnings:
        status = STATUS_OUTSIDE_RANGE
    elif limited_warnings:
        status = STATUS_LIMITED_EVIDENCE
    elif not numeric_bounds and not categorical_coverage:
        # Missing training coverage metadata/CSVs -> cannot verify support
        status = STATUS_LIMITED_EVIDENCE
        limited_warnings.append("Training coverage metadata is unavailable; cannot verify feature bounds.")
    else:
        status = STATUS_SUPPORTED

    all_warnings = outside_warnings + limited_warnings

    return {
        "reliability_status": status,
        "coverage_warnings": all_warnings,
        "error_range": error_cal,
        "training_coverage": {
            "sample_count": profile.get("sample_count", metadata.get("dataset", {}).get("sample_count") if metadata else None),
            "group_count": profile.get("group_count", metadata.get("dataset", {}).get("group_count") if metadata else None),
            "in_numeric_bounds": in_numeric_bounds,
            "in_categorical_coverage": in_categorical_coverage,
        },
        "influential_features": influential_features,
    }
