"""
BuildWise-AI — Phase 14: Reproducible ML Evaluation, Explainability, and Reliability Profiling

Evaluates the existing CPU and GPU Ridge Regression pipelines against DummyRegressor
baselines using strict group-aware validation (GroupKFold + GroupShuffleSplit),
computes grouped feature importance (Ridge coefficients + GroupKFold OOF permutation
importance), generates SVG diagnostic plots, writes reliability calibration profiles,
and produces comprehensive evaluation documentation and model cards.

Does NOT retrain or overwrite serialized production model artifacts.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline

from experiments.performance_prediction import config
from experiments.performance_prediction.evaluate import (
    df_to_markdown,
    generate_svg_scatter_plot,
    get_feature_importances,
)
from experiments.performance_prediction.inference import (
    CPU_MODEL_PATH,
    GPU_MODEL_PATH,
    load_cpu_metadata,
    load_cpu_model,
    load_gpu_metadata,
    load_gpu_model,
)
from experiments.performance_prediction.reliability import (
    RELIABILITY_PROFILES_PATH,
    compute_training_coverage_profile,
)
from experiments.performance_prediction.train import (
    build_cpu_engineered_preprocessing_pipeline,
    build_gpu_engineered_preprocessing_pipeline,
    build_preprocessing_pipeline,
)

REPORTS_DIR = config.CURRENT_DIR / "reports"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_no_group_leakage(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    group_col: str = "group_id",
) -> None:
    """Asserts that no validation group appears in the training partition."""
    train_groups = set(df.iloc[train_idx][group_col].astype(str))
    val_groups = set(df.iloc[val_idx][group_col].astype(str))
    overlap = train_groups.intersection(val_groups)
    if overlap:
        raise AssertionError(f"Group leakage detected across split: {overlap}")


def evaluate_group_cv_and_holdout(
    df: pd.DataFrame,
    numeric_features: List[str],
    categorical_features: List[str],
    target_col: str,
    group_col: str,
    alpha: float,
    n_splits: int,
    holdout_test_size: float = 0.20,
    holdout_random_state: int = 42,
    preprocessor_builder: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Reproducibly evaluates Ridge(alpha) and DummyRegressor(mean) using:
      1. GroupKFold CV (with preprocessing fitted strictly inside each training fold)
      2. GroupShuffleSplit Holdout (with preprocessing fitted strictly on train groups)
    Returns fold metrics, OOF predictions, holdout predictions, and baseline comparison.
    """
    prep_fn = preprocessor_builder or build_preprocessing_pipeline
    all_features = numeric_features + categorical_features
    X = df[all_features].copy()
    y = df[target_col].values.astype(float)
    groups = df[group_col].values

    gkf = GroupKFold(n_splits=n_splits)

    oof_preds_ridge = np.zeros(len(df), dtype=float)
    oof_preds_dummy = np.zeros(len(df), dtype=float)
    oof_folds = np.zeros(len(df), dtype=int)

    ridge_fold_metrics = []
    dummy_fold_metrics = []

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups), 1):
        verify_no_group_leakage(df, train_idx, val_idx, group_col=group_col)

        X_train, y_train = X.iloc[train_idx], y[train_idx]
        X_val, y_val = X.iloc[val_idx], y[val_idx]

        # Fit Ridge pipeline strictly on training fold
        ridge_pipe = Pipeline([
            ("preprocessor", prep_fn(numeric_features, categorical_features)),
            ("regressor", Ridge(alpha=alpha, random_state=42)),
        ])
        ridge_pipe.fit(X_train, y_train)
        pred_r = ridge_pipe.predict(X_val)
        oof_preds_ridge[val_idx] = pred_r
        oof_folds[val_idx] = fold_idx

        ridge_fold_metrics.append({
            "fold": fold_idx,
            "val_samples": int(len(val_idx)),
            "val_groups": sorted(set(df.iloc[val_idx][group_col].astype(str))),
            "mae": float(mean_absolute_error(y_val, pred_r)),
            "rmse": float(root_mean_squared_error(y_val, pred_r)),
            "r2": float(r2_score(y_val, pred_r)),
        })

        # Fit Dummy baseline strictly on training fold
        dummy_pipe = Pipeline([
            ("preprocessor", build_preprocessing_pipeline(numeric_features, categorical_features)),
            ("regressor", DummyRegressor(strategy="mean")),
        ])
        dummy_pipe.fit(X_train, y_train)
        pred_d = dummy_pipe.predict(X_val)
        oof_preds_dummy[val_idx] = pred_d

        dummy_fold_metrics.append({
            "fold": fold_idx,
            "mae": float(mean_absolute_error(y_val, pred_d)),
            "rmse": float(root_mean_squared_error(y_val, pred_d)),
            "r2": float(r2_score(y_val, pred_d)),
        })

    # Holdout split via GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=holdout_test_size, random_state=holdout_random_state)
    h_train_idx, h_test_idx = next(gss.split(X, y, groups=groups))
    verify_no_group_leakage(df, h_train_idx, h_test_idx, group_col=group_col)

    X_h_train, y_h_train = X.iloc[h_train_idx], y[h_train_idx]
    X_h_test, y_h_test = X.iloc[h_test_idx], y[h_test_idx]

    h_ridge_pipe = Pipeline([
        ("preprocessor", prep_fn(numeric_features, categorical_features)),
        ("regressor", Ridge(alpha=alpha, random_state=42)),
    ])
    h_ridge_pipe.fit(X_h_train, y_h_train)
    h_pred_ridge = h_ridge_pipe.predict(X_h_test)

    h_dummy_pipe = Pipeline([
        ("preprocessor", prep_fn(numeric_features, categorical_features)),
        ("regressor", DummyRegressor(strategy="mean")),
    ])
    h_dummy_pipe.fit(X_h_train, y_h_train)
    h_pred_dummy = h_dummy_pipe.predict(X_h_test)

    oof_residuals = y - oof_preds_ridge
    oof_abs_errors = np.abs(oof_residuals)

    return {
        "sample_count": int(len(df)),
        "group_count": int(df[group_col].nunique()),
        "groups": sorted(df[group_col].astype(str).unique().tolist()),
        "n_splits": int(n_splits),
        "ridge_cv": {
            "mae_mean": float(np.mean([m["mae"] for m in ridge_fold_metrics])),
            "mae_std": float(np.std([m["mae"] for m in ridge_fold_metrics])),
            "rmse_mean": float(np.mean([m["rmse"] for m in ridge_fold_metrics])),
            "rmse_std": float(np.std([m["rmse"] for m in ridge_fold_metrics])),
            "r2_mean": float(np.mean([m["r2"] for m in ridge_fold_metrics])),
            "r2_std": float(np.std([m["r2"] for m in ridge_fold_metrics])),
            "oof_mae": float(mean_absolute_error(y, oof_preds_ridge)),
            "oof_rmse": float(root_mean_squared_error(y, oof_preds_ridge)),
            "oof_r2": float(r2_score(y, oof_preds_ridge)),
            "folds": ridge_fold_metrics,
        },
        "dummy_cv": {
            "mae_mean": float(np.mean([m["mae"] for m in dummy_fold_metrics])),
            "mae_std": float(np.std([m["mae"] for m in dummy_fold_metrics])),
            "rmse_mean": float(np.mean([m["rmse"] for m in dummy_fold_metrics])),
            "rmse_std": float(np.std([m["rmse"] for m in dummy_fold_metrics])),
            "r2_mean": float(np.mean([m["r2"] for m in dummy_fold_metrics])),
            "r2_std": float(np.std([m["r2"] for m in dummy_fold_metrics])),
        },
        "ridge_holdout": {
            "train_samples": int(len(h_train_idx)),
            "test_samples": int(len(h_test_idx)),
            "test_groups": sorted(set(df.iloc[h_test_idx][group_col].astype(str))),
            "target_std": float(np.std(y_h_test)),
            "full_target_std": float(np.std(y)),
            "mae": float(mean_absolute_error(y_h_test, h_pred_ridge)),
            "rmse": float(root_mean_squared_error(y_h_test, h_pred_ridge)),
            "r2": float(r2_score(y_h_test, h_pred_ridge)),
            "y_actual": y_h_test,
            "y_pred": h_pred_ridge,
        },
        "dummy_holdout": {
            "mae": float(mean_absolute_error(y_h_test, h_pred_dummy)),
            "rmse": float(root_mean_squared_error(y_h_test, h_pred_dummy)),
            "r2": float(r2_score(y_h_test, h_pred_dummy)),
        },
        "oof": {
            "y_actual": y,
            "y_pred": oof_preds_ridge,
            "residuals": oof_residuals,
            "abs_errors": oof_abs_errors,
            "folds": oof_folds,
            "error_quantiles": {
                "oof_mae": round(float(np.mean(oof_abs_errors)), 1),
                "oof_median_abs_error": round(float(np.median(oof_abs_errors)), 1),
                "oof_p80_abs_error": round(float(np.quantile(oof_abs_errors, 0.80)), 1),
                "oof_p90_abs_error": round(float(np.quantile(oof_abs_errors, 0.90)), 1),
                "basis": "Empirically calibrated from GroupKFold out-of-fold validation residuals (not a probability)",
            },
        },
    }


def compute_grouped_feature_importance(
    df: pd.DataFrame,
    pipeline: Pipeline,
    numeric_features: List[str],
    categorical_features: List[str],
    target_col: str,
    group_col: str,
    alpha: float,
    n_splits: int,
    n_repeats: int = 10,
    random_state: int = 42,
    preprocessor_builder: Optional[Any] = None,
) -> pd.DataFrame:
    """
    Computes two complementary explainability measures without data leakage:
      1. Grouped Standardized Ridge Coefficients:
         - Numeric features: direct standardized coefficient from the serialized Ridge model.
         - Categorical features: L2-norm and max-abs across one-hot encoded levels.
      2. Group-Aware OOF Permutation Importance:
         - Permutes each raw input feature (before preprocessing, naturally grouping
           multi-level categoricals) inside each GroupKFold validation fold.
    """
    # 1. Extract coefficients from the fitted pipeline
    raw_weights_df = get_feature_importances(pipeline, numeric_features, categorical_features)

    grouped_coef_info: Dict[str, Dict[str, Any]] = {}
    for feat in numeric_features:
        sub = raw_weights_df[raw_weights_df["feature"] == feat]
        w = float(sub["weight"].iloc[0]) if not sub.empty else 0.0
        grouped_coef_info[feat] = {
            "feature_type": "numeric",
            "ridge_coef_signed": w,
            "ridge_coef_magnitude": abs(w),
            "encoded_levels": 1,
        }

    for feat in categorical_features:
        prefix = f"{feat}_"
        sub = raw_weights_df[raw_weights_df["feature"].str.startswith(prefix)]
        if sub.empty:
            l2_norm, max_abs, n_levels = 0.0, 0.0, 0
        else:
            vals = sub["weight"].values.astype(float)
            l2_norm = float(np.linalg.norm(vals))
            max_abs = float(np.max(np.abs(vals)))
            n_levels = int(len(vals))
        grouped_coef_info[feat] = {
            "feature_type": "categorical (grouped)",
            "ridge_coef_signed": None,
            "ridge_coef_magnitude": l2_norm,
            "ridge_max_level_abs": max_abs,
            "encoded_levels": n_levels,
        }

    # 2. Group-Aware Out-of-Fold Permutation Importance
    all_features = numeric_features + categorical_features
    X = df[all_features].copy()
    y = df[target_col].values.astype(float)
    groups = df[group_col].values

    gkf = GroupKFold(n_splits=n_splits)
    rng = np.random.default_rng(random_state)

    perm_r2_drops: Dict[str, List[float]] = {f: [] for f in all_features}
    perm_mae_increases: Dict[str, List[float]] = {f: [] for f in all_features}

    for train_idx, val_idx in gkf.split(X, y, groups=groups):
        verify_no_group_leakage(df, train_idx, val_idx, group_col=group_col)
        X_train, y_train = X.iloc[train_idx], y[train_idx]
        X_val, y_val = X.iloc[val_idx], y[val_idx]

        fold_pipe = Pipeline([
            ("preprocessor", (preprocessor_builder or build_preprocessing_pipeline)(numeric_features, categorical_features)),
            ("regressor", Ridge(alpha=alpha, random_state=42)),
        ])
        fold_pipe.fit(X_train, y_train)
        base_pred = fold_pipe.predict(X_val)
        base_r2 = float(r2_score(y_val, base_pred))
        base_mae = float(mean_absolute_error(y_val, base_pred))

        for feat in all_features:
            fold_drops = []
            fold_mae_inc = []
            for _ in range(n_repeats):
                X_perm = X_val.copy()
                X_perm[feat] = rng.permutation(X_perm[feat].values)
                perm_pred = fold_pipe.predict(X_perm)
                fold_drops.append(base_r2 - float(r2_score(y_val, perm_pred)))
                fold_mae_inc.append(float(mean_absolute_error(y_val, perm_pred)) - base_mae)
            perm_r2_drops[feat].append(float(np.mean(fold_drops)))
            perm_mae_increases[feat].append(float(np.mean(fold_mae_inc)))

    rows = []
    for feat in all_features:
        cinfo = grouped_coef_info[feat]
        r2_drop_mean = float(np.mean(perm_r2_drops[feat]))
        r2_drop_std = float(np.std(perm_r2_drops[feat]))
        mae_inc_mean = float(np.mean(perm_mae_increases[feat]))
        rows.append({
            "feature": feat,
            "feature_type": cinfo["feature_type"],
            "encoded_levels": cinfo["encoded_levels"],
            "oof_perm_r2_drop_mean": round(r2_drop_mean, 4),
            "oof_perm_r2_drop_std": round(r2_drop_std, 4),
            "oof_perm_mae_increase": round(mae_inc_mean, 1),
            "ridge_coef_signed": round(cinfo["ridge_coef_signed"], 1) if cinfo["ridge_coef_signed"] is not None else None,
            "ridge_coef_magnitude": round(cinfo["ridge_coef_magnitude"], 1),
        })

    result_df = pd.DataFrame(rows).sort_values(
        by=["oof_perm_r2_drop_mean", "ridge_coef_magnitude"], ascending=False
    ).reset_index(drop=True)
    return result_df


def generate_svg_histogram(
    values: np.ndarray,
    title: str,
    x_label: str,
    output_path: Path,
    mae_val: Optional[float] = None,
    bar_color: str = "#3b82f6",
) -> None:
    """Generates a standalone SVG histogram of residuals/errors."""
    width, height = 650, 440
    margin_left, margin_right = 70, 35
    margin_top, margin_bottom = 60, 65
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    counts, bin_edges = np.histogram(values, bins=min(14, max(6, len(values) // 8)))
    max_count = int(np.max(counts)) or 1
    min_x, max_x = float(bin_edges[0]), float(bin_edges[-1])
    if min_x == max_x:
        min_x -= 1.0
        max_x += 1.0

    def scale_x(v: float) -> float:
        return margin_left + ((v - min_x) / (max_x - min_x)) * plot_w

    def scale_y(c: float) -> float:
        return margin_top + plot_h - (c / (max_count * 1.15)) * plot_h

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background-color: #ffffff; font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif;">',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-size="16" font-weight="bold" fill="#1e293b">{title}</text>',
    ]

    # Gridlines
    for yt in np.linspace(0, max_count, 5):
        sy = scale_y(yt)
        svg.append(f'<line x1="{margin_left}" y1="{sy:.1f}" x2="{margin_left + plot_w}" y2="{sy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{margin_left - 10}" y="{sy + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{yt:.0f}</text>')

    for xt in np.linspace(min_x, max_x, 6):
        sx = scale_x(xt)
        svg.append(f'<text x="{sx:.1f}" y="{margin_top + plot_h + 18}" text-anchor="middle" font-size="11" fill="#64748b">{xt:,.0f}</text>')

    # Bars
    for idx, count in enumerate(counts):
        x0 = scale_x(float(bin_edges[idx]))
        x1 = scale_x(float(bin_edges[idx + 1]))
        bar_w = max(2.0, x1 - x0 - 2.0)
        y0 = scale_y(float(count))
        bar_h = (margin_top + plot_h) - y0
        svg.append(f'<rect x="{x0 + 1:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{bar_color}" fill-opacity="0.82" stroke="#1e3a8a" stroke-width="0.8" rx="2"/>')

    # Zero line
    if min_x <= 0 <= max_x:
        xz = scale_x(0.0)
        svg.append(f'<line x1="{xz:.1f}" y1="{margin_top}" x2="{xz:.1f}" y2="{margin_top + plot_h}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="4 4"/>')

    svg.append(f'<rect x="{margin_left}" y="{margin_top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#94a3b8" stroke-width="1.5"/>')
    svg.append(f'<text x="{margin_left + plot_w/2}" y="{height - 15}" text-anchor="middle" font-size="13" font-weight="600" fill="#334155">{x_label}</text>')
    svg.append(f'<text x="20" y="{margin_top + plot_h/2}" text-anchor="middle" font-size="13" font-weight="600" fill="#334155" transform="rotate(-90 20 {margin_top + plot_h/2})">Observation Count</text>')

    # Summary box
    mean_r = float(np.mean(values))
    med_r = float(np.median(values))
    box_w, box_h = 175, 68
    bx, by = margin_left + 12, margin_top + 12
    svg.append(f'<rect x="{bx}" y="{by}" width="{box_w}" height="{box_h}" fill="#f8fafc" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="1" rx="4"/>')
    svg.append(f'<text x="{bx+10}" y="{by+20}" font-size="11" font-weight="600" fill="#475569">Mean Residual: <tspan fill="#0f172a">{mean_r:+,.1f} pts</tspan></text>')
    svg.append(f'<text x="{bx+10}" y="{by+38}" font-size="11" font-weight="600" fill="#475569">Median Residual: <tspan fill="#0f172a">{med_r:+,.1f} pts</tspan></text>')
    if mae_val is not None:
        svg.append(f'<text x="{bx+10}" y="{by+56}" font-size="11" font-weight="600" fill="#475569">OOF MAE: <tspan fill="#0f172a">{mae_val:,.1f} pts</tspan></text>')

    svg.append("</svg>")
    output_path.write_text("\n".join(svg), encoding="utf-8")


def generate_svg_feature_importance(
    imp_df: pd.DataFrame,
    title: str,
    output_path: Path,
    bar_color: str = "#4f46e5",
) -> None:
    """Generates a horizontal bar chart SVG for grouped feature permutation importance."""
    width, height = 680, 420
    margin_left, margin_right = 190, 75
    margin_top, margin_bottom = 60, 55
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    df_plot = imp_df.sort_values(by="oof_perm_r2_drop_mean", ascending=True).reset_index(drop=True)
    max_val = max(0.05, float(df_plot["oof_perm_r2_drop_mean"].max()) * 1.15)
    min_val = min(0.0, float(df_plot["oof_perm_r2_drop_mean"].min()))

    def scale_x(v: float) -> float:
        return margin_left + ((v - min_val) / (max_val - min_val)) * plot_w

    n_bars = len(df_plot)
    row_h = plot_h / max(1, n_bars)
    bar_h = min(26.0, row_h * 0.65)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background-color: #ffffff; font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif;">',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-size="15" font-weight="bold" fill="#1e293b">{title}</text>',
        f'<text x="{width/2}" y="46" text-anchor="middle" font-size="11" fill="#64748b">GroupKFold Out-of-Fold Permutation Importance (Mean R² Drop; Correlation != Causation)</text>',
    ]

    for xt in np.linspace(min_val, max_val, 5):
        sx = scale_x(xt)
        svg.append(f'<line x1="{sx:.1f}" y1="{margin_top}" x2="{sx:.1f}" y2="{margin_top + plot_h}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{sx:.1f}" y="{margin_top + plot_h + 18}" text-anchor="middle" font-size="11" fill="#64748b">{xt:.2f}</text>')

    zero_x = scale_x(0.0)
    for idx, row in df_plot.iterrows():
        val = float(row["oof_perm_r2_drop_mean"])
        cy = margin_top + (idx + 0.5) * row_h
        y0 = cy - bar_h / 2
        x_end = scale_x(val)
        bx = min(zero_x, x_end)
        bw = max(2.0, abs(x_end - zero_x))
        label = str(row["feature"])
        if row["feature_type"] != "numeric":
            label += " (grouped)"
        svg.append(f'<text x="{margin_left - 10}" y="{cy + 4:.1f}" text-anchor="end" font-size="12" font-weight="500" fill="#334155">{label}</text>')
        svg.append(f'<rect x="{bx:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" fill="{bar_color}" fill-opacity="0.85" rx="3"/>')
        svg.append(f'<text x="{x_end + 6:.1f}" y="{cy + 4:.1f}" font-size="11" font-weight="600" fill="#1e293b">{val:+.3f}</text>')

    svg.append(f'<line x1="{zero_x:.1f}" y1="{margin_top}" x2="{zero_x:.1f}" y2="{margin_top + plot_h}" stroke="#64748b" stroke-width="1.2"/>')
    svg.append(f'<text x="{margin_left + plot_w/2}" y="{height - 12}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Mean R² Decrease When Feature Permuted in Validation Folds</text>')
    svg.append("</svg>")
    output_path.write_text("\n".join(svg), encoding="utf-8")


def run_phase14_evaluation_and_reporting() -> Dict[str, Any]:
    """
    Runs the full Phase 14 reproducible evaluation, explainability, visualization,
    reliability profiling, and documentation generation suite.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cpu_df = pd.read_csv(config.CPU_TRAINING_CSV)
    gpu_df = pd.read_csv(config.GPU_TRAINING_CSV)
    cpu_model = load_cpu_model()
    gpu_model = load_gpu_model()
    cpu_meta = load_cpu_metadata()
    gpu_meta = load_gpu_metadata()

    cpu_alpha = float(cpu_meta.get("hyperparameters", {}).get("alpha", 10.0))
    cpu_splits = int(cpu_meta.get("validation_strategy", {}).get("cv_splits", 5))
    cpu_prep_fn = (
        build_cpu_engineered_preprocessing_pipeline
        if cpu_meta.get("features", {}).get("engineered_features")
        else build_preprocessing_pipeline
    )
    gpu_alpha = float(gpu_meta.get("hyperparameters", {}).get("alpha", 1.0))
    gpu_splits = int(gpu_meta.get("validation_strategy", {}).get("cv_splits", 4))
    gpu_prep_fn = (
        build_gpu_engineered_preprocessing_pipeline
        if gpu_meta.get("features", {}).get("engineered_features")
        else build_preprocessing_pipeline
    )

    # 1. Reproducible group-aware evaluation
    cpu_eval = evaluate_group_cv_and_holdout(
        df=cpu_df,
        numeric_features=config.CPU_NUMERIC_FEATURES,
        categorical_features=config.CPU_CATEGORICAL_FEATURES,
        target_col=config.CPU_TARGET,
        group_col="group_id",
        alpha=cpu_alpha,
        n_splits=cpu_splits,
        preprocessor_builder=cpu_prep_fn,
    )
    gpu_eval = evaluate_group_cv_and_holdout(
        df=gpu_df,
        numeric_features=config.GPU_NUMERIC_FEATURES,
        categorical_features=config.GPU_CATEGORICAL_FEATURES,
        target_col=config.GPU_TARGET,
        group_col="group_id",
        alpha=gpu_alpha,
        n_splits=gpu_splits,
        preprocessor_builder=gpu_prep_fn,
    )

    # Save OOF predictions CSVs
    cpu_oof_df = cpu_df[["component_id", "model", "group_id"]].copy()
    cpu_oof_df["cv_fold"] = cpu_eval["oof"]["folds"]
    cpu_oof_df["actual_cinebench_r23"] = cpu_eval["oof"]["y_actual"]
    cpu_oof_df["oof_predicted_cinebench_r23"] = np.round(cpu_eval["oof"]["y_pred"], 1)
    cpu_oof_df["oof_residual"] = np.round(cpu_eval["oof"]["residuals"], 1)
    cpu_oof_df["oof_abs_error"] = np.round(cpu_eval["oof"]["abs_errors"], 1)
    cpu_oof_df.to_csv(REPORTS_DIR / "cpu_cv_oof_predictions.csv", index=False)

    gpu_oof_df = gpu_df[["component_id", "model", "group_id"]].copy()
    gpu_oof_df["cv_fold"] = gpu_eval["oof"]["folds"]
    gpu_oof_df["actual_timespy_graphics"] = gpu_eval["oof"]["y_actual"]
    gpu_oof_df["oof_predicted_timespy_graphics"] = np.round(gpu_eval["oof"]["y_pred"], 1)
    gpu_oof_df["oof_residual"] = np.round(gpu_eval["oof"]["residuals"], 1)
    gpu_oof_df["oof_abs_error"] = np.round(gpu_eval["oof"]["abs_errors"], 1)
    gpu_oof_df.to_csv(REPORTS_DIR / "gpu_cv_oof_predictions.csv", index=False)

    # 2. Grouped feature importance (Ridge coefficients + GroupKFold OOF permutation)
    cpu_imp = compute_grouped_feature_importance(
        df=cpu_df,
        pipeline=cpu_model,
        numeric_features=config.CPU_NUMERIC_FEATURES,
        categorical_features=config.CPU_CATEGORICAL_FEATURES,
        target_col=config.CPU_TARGET,
        group_col="group_id",
        alpha=cpu_alpha,
        n_splits=cpu_splits,
        preprocessor_builder=cpu_prep_fn,
    )
    gpu_imp = compute_grouped_feature_importance(
        df=gpu_df,
        pipeline=gpu_model,
        numeric_features=config.GPU_NUMERIC_FEATURES,
        categorical_features=config.GPU_CATEGORICAL_FEATURES,
        target_col=config.GPU_TARGET,
        group_col="group_id",
        alpha=gpu_alpha,
        n_splits=gpu_splits,
        preprocessor_builder=gpu_prep_fn,
    )
    cpu_imp.to_csv(REPORTS_DIR / "cpu_feature_importance_summary.csv", index=False)
    gpu_imp.to_csv(REPORTS_DIR / "gpu_feature_importance_summary.csv", index=False)

    # 3. Generate SVG Visualizations (using OOF CV predictions)
    generate_svg_scatter_plot(
        x_vals=cpu_eval["oof"]["y_actual"],
        y_vals=cpu_eval["oof"]["y_pred"],
        title="CPU: Actual vs OOF Predicted Cinebench R23 Multi-Core",
        x_label="Empirical Cinebench R23 Multi-Core Score (pts)",
        y_label="OOF Predicted Score (pts)",
        output_path=REPORTS_DIR / "cpu_actual_vs_predicted.svg",
        identity_line=True,
        stats={
            "CV R² (mean)": cpu_eval["ridge_cv"]["r2_mean"],
            "CV MAE": cpu_eval["ridge_cv"]["mae_mean"],
            "Holdout R²": cpu_eval["ridge_holdout"]["r2"],
            "Holdout MAE": cpu_eval["ridge_holdout"]["mae"],
        },
        point_color="#0284c7",
    )
    generate_svg_scatter_plot(
        x_vals=cpu_eval["oof"]["y_pred"],
        y_vals=cpu_eval["oof"]["residuals"],
        title="CPU: OOF Residuals vs Predicted Score (Cinebench R23)",
        x_label="OOF Predicted Cinebench R23 Score (pts)",
        y_label="Residual: Actual - Predicted (pts)",
        output_path=REPORTS_DIR / "cpu_residuals.svg",
        identity_line=False,
        stats={
            "Mean Residual": float(np.mean(cpu_eval["oof"]["residuals"])),
            "Std Residual": float(np.std(cpu_eval["oof"]["residuals"])),
            "OOF MAE": cpu_eval["ridge_cv"]["oof_mae"],
        },
        point_color="#0369a1",
    )
    generate_svg_histogram(
        values=cpu_eval["oof"]["residuals"],
        title="CPU: Out-of-Fold Error Distribution (Cinebench R23)",
        x_label="Prediction Residual: Actual - Predicted (pts)",
        output_path=REPORTS_DIR / "cpu_error_distribution.svg",
        mae_val=cpu_eval["ridge_cv"]["oof_mae"],
        bar_color="#0284c7",
    )
    generate_svg_feature_importance(
        imp_df=cpu_imp,
        title="CPU: Feature Importance (Cinebench R23 Multi-Core)",
        output_path=REPORTS_DIR / "cpu_feature_importance.svg",
        bar_color="#4f46e5",
    )

    generate_svg_scatter_plot(
        x_vals=gpu_eval["oof"]["y_actual"],
        y_vals=gpu_eval["oof"]["y_pred"],
        title="GPU: Actual vs OOF Predicted 3DMark Time Spy Graphics",
        x_label="Empirical 3DMark Time Spy Graphics Score (pts)",
        y_label="OOF Predicted Score (pts)",
        output_path=REPORTS_DIR / "gpu_actual_vs_predicted.svg",
        identity_line=True,
        stats={
            "CV R² (mean)": gpu_eval["ridge_cv"]["r2_mean"],
            "CV MAE": gpu_eval["ridge_cv"]["mae_mean"],
            "Holdout MAE": gpu_eval["ridge_holdout"]["mae"],
        },
        point_color="#10b981",
    )
    generate_svg_scatter_plot(
        x_vals=gpu_eval["oof"]["y_pred"],
        y_vals=gpu_eval["oof"]["residuals"],
        title="GPU: OOF Residuals vs Predicted Score (Time Spy Graphics)",
        x_label="OOF Predicted Time Spy Graphics Score (pts)",
        y_label="Residual: Actual - Predicted (pts)",
        output_path=REPORTS_DIR / "gpu_residuals.svg",
        identity_line=False,
        stats={
            "Mean Residual": float(np.mean(gpu_eval["oof"]["residuals"])),
            "Std Residual": float(np.std(gpu_eval["oof"]["residuals"])),
            "OOF MAE": gpu_eval["ridge_cv"]["oof_mae"],
        },
        point_color="#059669",
    )
    generate_svg_histogram(
        values=gpu_eval["oof"]["residuals"],
        title="GPU: Out-of-Fold Error Distribution (Time Spy Graphics)",
        x_label="Prediction Residual: Actual - Predicted (pts)",
        output_path=REPORTS_DIR / "gpu_error_distribution.svg",
        mae_val=gpu_eval["ridge_cv"]["oof_mae"],
        bar_color="#10b981",
    )
    generate_svg_feature_importance(
        imp_df=gpu_imp,
        title="GPU: Feature Importance (3DMark Time Spy Graphics)",
        output_path=REPORTS_DIR / "gpu_feature_importance.svg",
        bar_color="#059669",
    )

    # 4. Write Reliability Profiles JSON for runtime service
    cpu_profile = compute_training_coverage_profile(
        cpu_df, config.CPU_NUMERIC_FEATURES, config.CPU_CATEGORICAL_FEATURES
    )
    cpu_profile["error_calibration"] = cpu_eval["oof"]["error_quantiles"]
    cpu_profile["influential_features"] = cpu_imp.head(5)[
        ["feature", "feature_type", "oof_perm_r2_drop_mean", "ridge_coef_signed"]
    ].replace({np.nan: None}).to_dict(orient="records")

    gpu_profile = compute_training_coverage_profile(
        gpu_df, config.GPU_NUMERIC_FEATURES, config.GPU_CATEGORICAL_FEATURES
    )
    gpu_profile["error_calibration"] = gpu_eval["oof"]["error_quantiles"]
    gpu_profile["influential_features"] = gpu_imp.head(5)[
        ["feature", "feature_type", "oof_perm_r2_drop_mean", "ridge_coef_signed"]
    ].replace({np.nan: None}).to_dict(orient="records")

    profiles_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cpu": cpu_profile,
        "gpu": gpu_profile,
    }
    with open(RELIABILITY_PROFILES_PATH, "w", encoding="utf-8") as f:
        json.dump(profiles_payload, f, indent=2)

    # 5. Write Comprehensive Evaluation Report & Model Cards
    _write_model_evaluation_report(cpu_eval, gpu_eval, cpu_imp, gpu_imp, cpu_meta, gpu_meta, gpu_profile)
    _write_model_cards(cpu_eval, gpu_eval, cpu_imp, gpu_imp, cpu_meta, gpu_meta, cpu_profile, gpu_profile)

    return {
        "cpu_eval": cpu_eval,
        "gpu_eval": gpu_eval,
        "cpu_importance": cpu_imp,
        "gpu_importance": gpu_imp,
        "profiles": profiles_payload,
    }


def _write_model_evaluation_report(
    cpu_eval: Dict[str, Any],
    gpu_eval: Dict[str, Any],
    cpu_imp: pd.DataFrame,
    gpu_imp: pd.DataFrame,
    cpu_meta: Dict[str, Any],
    gpu_meta: Dict[str, Any],
    gpu_profile: Dict[str, Any],
) -> None:
    """Writes the full 17-section evaluation report to reports/model_evaluation_report.md."""
    cpu_cv = cpu_eval["ridge_cv"]
    cpu_dum = cpu_eval["dummy_cv"]
    cpu_h = cpu_eval["ridge_holdout"]
    cpu_dh = cpu_eval["dummy_holdout"]

    gpu_cv = gpu_eval["ridge_cv"]
    gpu_dum = gpu_eval["dummy_cv"]
    gpu_h = gpu_eval["ridge_holdout"]
    gpu_dh = gpu_eval["dummy_holdout"]

    cpu_alpha = float(cpu_meta.get("hyperparameters", {}).get("alpha", 25.0))
    cpu_splits = int(cpu_meta.get("validation_strategy", {}).get("cv_splits", len(cpu_cv.get("folds", []))))
    gpu_alpha = float(gpu_meta.get("hyperparameters", {}).get("alpha", 0.1))
    gpu_splits = int(gpu_meta.get("validation_strategy", {}).get("cv_splits", len(gpu_cv.get("folds", []))))

    cpu_missing_base = int(pd.read_csv(config.CPU_TRAINING_CSV)["base_clock_ghz"].isna().sum())
    cpu_y_min = float(cpu_eval["oof"]["y_actual"].min())
    cpu_y_max = float(cpu_eval["oof"]["y_actual"].max())
    gpu_y_min = float(gpu_eval["oof"]["y_actual"].min())
    gpu_y_max = float(gpu_eval["oof"]["y_actual"].max())
    cpu_algo_desc = (
        "`build_cpu_engineered_preprocessing_pipeline` (physical interactions + median impute + `StandardScaler` + `OneHotEncoder`) -> `Ridge(alpha="
        f"{cpu_alpha}, random_state=42)`"
        if cpu_meta.get("features", {}).get("engineered_features")
        else f"`ColumnTransformer` -> `Ridge(alpha={cpu_alpha}, random_state=42)`"
    )

    sparse_gpu_archs = [
        k for k, v in sorted(gpu_profile.get("categorical_coverage", {}).get("architecture", {}).items())
        if int(v) < 5
    ]
    sparse_gpu_arch_str = ", ".join(f"`{a}`" for a in sparse_gpu_archs) or "None"
    report = f"""# BuildWise-AI — ML Model Evaluation, Reliability & Explainability Report

## 1. Project and Model Overview

BuildWise-AI uses two supervised scikit-learn regression pipelines to estimate empirical benchmark performance for CPUs and GPUs when direct benchmark measurements are unavailable or for side-by-side upgrade comparisons. Both production pipelines use regularized linear regression (Ridge Regression) paired with leakage-safe preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`).

- **CPU Model:** `buildwise_cpu_perf_regressor_v1` — Ridge Regression (\\(\\alpha = {cpu_alpha}\\)) predicting **Cinebench R23 Multi-Core Score (pts)**.
- **GPU Model:** `buildwise_gpu_perf_regressor_v1` — Ridge Regression (\\(\\alpha = {gpu_alpha}\\)) predicting **3DMark Time Spy Graphics Score (pts)**.

---

## 2. CPU Training Dataset Description

- **Source File:** `experiments/performance_prediction/data/cpu_training_dataset.csv`
- **Observations:** **{cpu_eval['sample_count']}** CPUs with verified Cinebench R23 Multi-Core scores.
- **Validation Groups (`group_id`):** **{cpu_eval['group_count']}** platform/socket families (`{', '.join(cpu_eval['groups'])}`).
- **Missing Data:** `base_clock_ghz` has {cpu_missing_base} missing entries; imputed using training-fold median inside `Pipeline`.

---

## 3. GPU Training Dataset Description

- **Source File:** `experiments/performance_prediction/data/gpu_training_dataset.csv`
- **Observations:** **{gpu_eval['sample_count']}** GPUs with verified 3DMark Time Spy Graphics scores.
- **Validation Groups (`group_id`):** **{gpu_eval['group_count']}** physical silicon die families (`{', '.join(gpu_eval['groups'])}`).
- **Coverage Note:** Covers NVIDIA (Blackwell, Ada Lovelace, Ampere, Turing, Pascal, Maxwell), AMD (RDNA 4, RDNA 3, RDNA 2, RDNA 1, Polaris), and Intel (Xe2-HPG, Xe-HPG), with sparse coverage (`< 5` samples) on legacy/single-die families ({sparse_gpu_arch_str}).

---

## 4. Input Features

- **CPU Numeric (5 + 6 engineered interactions):** `cores`, `threads`, `boost_clock_ghz`, `base_clock_ghz`, `tdp_w`
- **CPU Categorical (3):** `brand`, `socket`, `ram_type`
- **GPU Numeric (6):** `vram_gb`, `memory_bus_width_bits`, `memory_bandwidth_gbps`, `base_clock_mhz`, `boost_clock_mhz`, `board_power_w`
- **GPU Categorical (3):** `architecture`, `chipmaker`, `memory_type`

---

## 5. Prediction Targets

- **CPU Target:** `cinebench_r23_multi_core_score` (Cinebench R23 Multi-Core Score, in `pts`, range {cpu_y_min:,.0f} – {cpu_y_max:,.0f} pts).
- **GPU Target:** `timespy_graphics_score` (3DMark Time Spy Graphics Score, in `pts`, range {gpu_y_min:,.0f} – {gpu_y_max:,.0f} pts).

---

## 6. Model Algorithms and Hyperparameters

- **CPU Pipeline:** {cpu_algo_desc}.
- **GPU Pipeline:** Same leakage-safe `ColumnTransformer` -> `Ridge(alpha={gpu_alpha}, random_state=42)`.

---

## 7. Train/Validation Split Methodology

- **Cross-Validation:** `GroupKFold` (`n_splits={cpu_splits}` for CPU, `n_splits={gpu_splits}` for GPU) on `group_id`.
- **Holdout Evaluation:** `GroupShuffleSplit` (`test_size=0.20`, `random_state=42`) on `group_id`.

---

## 8. Group Leakage Prevention

- All preprocessing transformers (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) are fitted **exclusively inside each training fold** and never on the full dataset.
- Every CV fold and holdout split is programmatically verified via `verify_no_group_leakage` (`train_groups.isdisjoint(val_groups)`), guaranteeing that no CPU socket platform or GPU silicon die leaks across train and validation partitions.

---

## 9. Cross-Validation Results

| Model | CV Folds | CV R² (Mean ± Std) | CV MAE (Mean ± Std) | CV RMSE (Mean ± Std) | OOF R² | OOF MAE |
|---|---:|---:|---:|---:|---:|---:|
| CPU Ridge (alpha={cpu_alpha}) | {cpu_splits} | {cpu_cv['r2_mean']:.4f} ± {cpu_cv['r2_std']:.4f} | {cpu_cv['mae_mean']:,.1f} ± {cpu_cv['mae_std']:,.1f} | {cpu_cv['rmse_mean']:,.1f} ± {cpu_cv['rmse_std']:,.1f} | {cpu_cv['oof_r2']:.4f} | {cpu_cv['oof_mae']:,.1f} |
| GPU Ridge (alpha={gpu_alpha}) | {gpu_splits} | {gpu_cv['r2_mean']:.4f} ± {gpu_cv['r2_std']:.4f} | {gpu_cv['mae_mean']:,.1f} ± {gpu_cv['mae_std']:,.1f} | {gpu_cv['rmse_mean']:,.1f} ± {gpu_cv['rmse_std']:,.1f} | {gpu_cv['oof_r2']:.4f} | {gpu_cv['oof_mae']:,.1f} |

---

## 10. Holdout Metrics

| Model | Train / Test Samples | Held-Out Groups | Holdout MAE | Holdout RMSE | Holdout R² |
|---|---:|---|---:|---:|---:|
| CPU Ridge (alpha={cpu_alpha}) | {cpu_h['train_samples']} / {cpu_h['test_samples']} | `{', '.join(cpu_h['test_groups'])}` | {cpu_h['mae']:,.1f} | {cpu_h['rmse']:,.1f} | {cpu_h['r2']:.4f} |
| GPU Ridge (alpha={gpu_alpha}) | {gpu_h['train_samples']} / {gpu_h['test_samples']} | `{', '.join(gpu_h['test_groups'])}` | {gpu_h['mae']:,.1f} | {gpu_h['rmse']:,.1f} | {gpu_h['r2']:.4f} |

**GPU Holdout Note:** On the deterministic `GroupShuffleSplit(random_state=42)` holdout across {gpu_h['test_samples']} held-out GPUs (`{', '.join(gpu_h['test_groups'])}`, target std **{gpu_h['target_std']:,.1f} pts** vs full dataset std **{gpu_h['full_target_std']:,.1f} pts**), GPU Ridge achieves Holdout R² = **{gpu_h['r2']:.4f}** and Holdout MAE = **{gpu_h['mae']:,.1f} pts** (vs DummyRegressor MAE = {gpu_dh['mae']:,.1f} pts).

---

## 11. Baseline Comparisons (DummyRegressor Mean)

| Model | Ridge CV MAE | Dummy CV MAE | Ridge Holdout MAE | Dummy Holdout MAE | Ridge CV R² | Dummy CV R² |
|---|---:|---:|---:|---:|---:|---:|
| CPU | {cpu_cv['mae_mean']:,.1f} | {cpu_dum['mae_mean']:,.1f} | {cpu_h['mae']:,.1f} | {cpu_dh['mae']:,.1f} | {cpu_cv['r2_mean']:.4f} | {cpu_dum['r2_mean']:.4f} |
| GPU | {gpu_cv['mae_mean']:,.1f} | {gpu_dum['mae_mean']:,.1f} | {gpu_h['mae']:,.1f} | {gpu_dh['mae']:,.1f} | {gpu_cv['r2_mean']:.4f} | {gpu_dum['r2_mean']:.4f} |

---

## 12. Actual vs Predicted Plots

Generated from out-of-fold GroupKFold validation predictions in `experiments/performance_prediction/reports/`:
- `cpu_actual_vs_predicted.svg`
- `gpu_actual_vs_predicted.svg`

---

## 13. Residual Analysis

Generated from out-of-fold GroupKFold validation residuals (`actual - predicted`):
- `cpu_residuals.svg` & `cpu_error_distribution.svg` — CPU OOF MAE: **{cpu_eval['oof']['error_quantiles']['oof_mae']:,.1f} pts**, 80th percentile abs error: **{cpu_eval['oof']['error_quantiles']['oof_p80_abs_error']:,.1f} pts**.
- `gpu_residuals.svg` & `gpu_error_distribution.svg` — GPU OOF MAE: **{gpu_eval['oof']['error_quantiles']['oof_mae']:,.1f} pts**, 80th percentile abs error: **{gpu_eval['oof']['error_quantiles']['oof_p80_abs_error']:,.1f} pts**.

---

## 14. Feature Importance Results

### CPU Feature Importance (Grouped OOF Permutation + Ridge Coefficients)

{df_to_markdown(cpu_imp)}

### GPU Feature Importance (Grouped OOF Permutation + Ridge Coefficients)

{df_to_markdown(gpu_imp)}

**Interpretation Caveats:**
- Feature importance reflects statistical association within the available training dataset, **not** physical causation.
- Hardware specifications are strongly collinear (e.g., CPU `cores` and `threads`; GPU `memory_bus_width_bits`, `memory_bandwidth_gbps`, and `vram_gb`). Permuting one correlated feature can underestimate shared variance or shift weight between correlated columns.

---

## 15. Prediction Reliability Methodology

At inference time, `experiments/performance_prediction/reliability.py` classifies each prediction into one of four categories using observed training distributions (no fabricated confidence probabilities):
1. **SUPPORTED:** All required features present, numeric specs within `[p05, p95]` (or well inside observed `[min, max]`), and categorical values observed with at least 5 training samples.
2. **LIMITED EVIDENCE:** Specs are within `[min, max]` and categories are known, but optional fields were median-imputed, values lie in the `[min, p05)` or `(p95, max]` tail, or a category has `< 5` training observations (e.g. Intel Xe2-HPG GPUs or HEDT CPU sockets).
3. **OUTSIDE TRAINING RANGE:** Numeric values fall outside observed `[min, max]` bounds, categorical values were unseen during training, or linear extrapolation hits a non-positive boundary.
4. **UNSUPPORTED:** Required features are missing/invalid, model artifact is unavailable, or component category is not CPU/GPU.

---

## 16. Limitations

1. **Linear Extrapolation:** Ridge regression assumes additive linear scaling in feature space; extreme core counts or unseen architectures can extrapolate inaccurately.
2. **GPU Sample Size & Sparse Dies:** {gpu_eval['sample_count']} GPU observations across {gpu_eval['group_count']} silicon dies; sparse architectures ({sparse_gpu_arch_str}, `< 5` samples) still carry elevated cross-architecture uncertainty (`LIMITED EVIDENCE`).
3. **Unmodeled Hardware Factors:** Cache sizes (e.g. AMD 3D V-Cache), shader/CUDA core counts, and power-limit throttling are not explicit features in the current schema.

---

## 17. Model Version Information

- **CPU Model:** `{cpu_meta.get('model_id')}` | Artifact SHA-256: `{_file_sha256(CPU_MODEL_PATH)[:16]}...` | Trained: `{cpu_meta.get('environment', {}).get('trained_at_utc')}`
- **GPU Model:** `{gpu_meta.get('model_id')}` | Artifact SHA-256: `{_file_sha256(GPU_MODEL_PATH)[:16]}...` | Trained: `{gpu_meta.get('environment', {}).get('trained_at_utc')}`
"""
    (REPORTS_DIR / "model_evaluation_report.md").write_text(report, encoding="utf-8")


def _write_model_cards(
    cpu_eval: Dict[str, Any],
    gpu_eval: Dict[str, Any],
    cpu_imp: pd.DataFrame,
    gpu_imp: pd.DataFrame,
    cpu_meta: Dict[str, Any],
    gpu_meta: Dict[str, Any],
    cpu_profile: Dict[str, Any],
    gpu_profile: Dict[str, Any],
) -> None:
    """Writes concise CPU and GPU model cards under reports/."""
    cpu_nb = cpu_profile.get("numeric_bounds", {})
    c_min = int(cpu_nb.get("cores", {}).get("min", 2))
    c_max = int(cpu_nb.get("cores", {}).get("max", 96))
    b_min = float(cpu_nb.get("boost_clock_ghz", {}).get("min", 3.1))
    b_max = float(cpu_nb.get("boost_clock_ghz", {}).get("max", 6.2))
    t_min = int(cpu_nb.get("tdp_w", {}).get("min", 46))
    t_max = int(cpu_nb.get("tdp_w", {}).get("max", 350))

    cpu_card = f"""# Model Card — BuildWise-AI CPU Performance Predictor

- **Model ID:** `{cpu_meta.get('model_id')}`
- **Algorithm:** {cpu_meta.get('selected_algorithm')}
- **Target:** `cinebench_r23_multi_core_score` (Cinebench R23 Multi-Core Score, pts)
- **Trained At (UTC):** `{cpu_meta.get('environment', {}).get('trained_at_utc')}`
- **Artifact:** `experiments/performance_prediction/models/best_cpu_pipeline.joblib` (SHA-256: `{_file_sha256(CPU_MODEL_PATH)}`)
- **Dataset:** `cpu_training_dataset.csv` ({cpu_eval['sample_count']} observations, {cpu_eval['group_count']} socket platform groups, SHA-256: `{cpu_meta.get('dataset', {}).get('sha256')}`)
- **Features (8 inputs + 6 engineered interactions):** `cores`, `threads`, `boost_clock_ghz`, `base_clock_ghz` (median-imputed when missing), `tdp_w`, `brand`, `socket`, `ram_type`
- **Validation (5-Fold GroupKFold):** R² = {cpu_eval['ridge_cv']['r2_mean']:.4f} ± {cpu_eval['ridge_cv']['r2_std']:.4f}, MAE = {cpu_eval['ridge_cv']['mae_mean']:,.1f} pts, RMSE = {cpu_eval['ridge_cv']['rmse_mean']:,.1f} pts (vs Dummy MAE = {cpu_eval['dummy_cv']['mae_mean']:,.1f} pts)
- **Holdout (GroupShuffleSplit, {cpu_eval['ridge_holdout']['test_samples']} CPUs):** R² = {cpu_eval['ridge_holdout']['r2']:.4f}, MAE = {cpu_eval['ridge_holdout']['mae']:,.1f} pts
- **OOF Error Range:** MAE = {cpu_profile['error_calibration']['oof_mae']:,.1f} pts, 80th pct abs error = {cpu_profile['error_calibration']['oof_p80_abs_error']:,.1f} pts
- **Top Influential Features (OOF Permutation R² Drop):** {', '.join(f"{r['feature']} ({r['oof_perm_r2_drop_mean']:+.3f})" for _, r in cpu_imp.head(3).iterrows())}
- **Intended Use & Limitations:** Estimates relative Cinebench R23 Multi-Core performance for desktop/workstation CPUs within observed specs ({c_min}–{c_max} cores, {b_min:.1f}–{b_max:.1f} GHz boost, {t_min}–{t_max} W TDP). Does not capture L3/3D V-Cache gaming effects or causal hardware physics.
"""
    (REPORTS_DIR / "cpu_model_card.md").write_text(cpu_card, encoding="utf-8")

    gpu_splits = int(gpu_meta.get("validation_strategy", {}).get("cv_splits", 5))
    nb = gpu_profile.get("numeric_bounds", {})
    vram_min = int(nb.get("vram_gb", {}).get("min", 2))
    vram_max = int(nb.get("vram_gb", {}).get("max", 32))
    bus_min = int(nb.get("memory_bus_width_bits", {}).get("min", 64))
    bus_max = int(nb.get("memory_bus_width_bits", {}).get("max", 512))
    pwr_min = int(nb.get("board_power_w", {}).get("min", 53))
    pwr_max = int(nb.get("board_power_w", {}).get("max", 575))

    sparse_gpu_archs = [
        k for k, v in sorted(gpu_profile.get("categorical_coverage", {}).get("architecture", {}).items())
        if int(v) < 5
    ]
    sparse_gpu_arch_card = ", ".join(sparse_gpu_archs) or "None"
    gpu_eng_count = len(gpu_meta.get("features", {}).get("engineered_features", []))
    gpu_feat_label = f"9 + {gpu_eng_count} engineered interactions" if gpu_eng_count else "9"
    gpu_card = f"""# Model Card — BuildWise-AI GPU Performance Predictor

- **Model ID:** `{gpu_meta.get('model_id')}`
- **Algorithm:** {gpu_meta.get('selected_algorithm')}
- **Target:** `timespy_graphics_score` (3DMark Time Spy Graphics Score, pts)
- **Trained At (UTC):** `{gpu_meta.get('environment', {}).get('trained_at_utc')}`
- **Artifact:** `experiments/performance_prediction/models/best_gpu_pipeline.joblib` (SHA-256: `{_file_sha256(GPU_MODEL_PATH)}`)
- **Dataset:** `gpu_training_dataset.csv` ({gpu_eval['sample_count']} observations, {gpu_eval['group_count']} physical silicon die groups, SHA-256: `{gpu_meta.get('dataset', {}).get('sha256')}`)
- **Features ({gpu_feat_label}):** `vram_gb`, `memory_bus_width_bits`, `memory_bandwidth_gbps`, `base_clock_mhz`, `boost_clock_mhz`, `board_power_w`, `architecture`, `chipmaker`, `memory_type`
- **Validation ({gpu_splits}-Fold GroupKFold):** R² = {gpu_eval['ridge_cv']['r2_mean']:.4f} ± {gpu_eval['ridge_cv']['r2_std']:.4f}, MAE = {gpu_eval['ridge_cv']['mae_mean']:,.1f} pts, RMSE = {gpu_eval['ridge_cv']['rmse_mean']:,.1f} pts (vs Dummy MAE = {gpu_eval['dummy_cv']['mae_mean']:,.1f} pts)
- **Holdout (GroupShuffleSplit, {gpu_eval['ridge_holdout']['test_samples']} GPUs):** MAE = {gpu_eval['ridge_holdout']['mae']:,.1f} pts, RMSE = {gpu_eval['ridge_holdout']['rmse']:,.1f} pts, R² = {gpu_eval['ridge_holdout']['r2']:.4f}
- **OOF Error Range:** MAE = {gpu_profile['error_calibration']['oof_mae']:,.1f} pts, 80th pct abs error = {gpu_profile['error_calibration']['oof_p80_abs_error']:,.1f} pts
- **Top Influential Features (OOF Permutation R² Drop):** {', '.join(f"{r['feature']} ({r['oof_perm_r2_drop_mean']:+.3f})" for _, r in gpu_imp.head(3).iterrows())}
- **Intended Use & Limitations:** Estimates relative 3DMark Time Spy Graphics performance for discrete desktop GPUs within observed specs ({vram_min}–{vram_max} GB VRAM, {bus_min}–{bus_max}-bit bus, {pwr_min}–{pwr_max} W TGP). Covers {gpu_eval['sample_count']} verified GPUs across {gpu_eval['group_count']} dies; sparse architectures ({sparse_gpu_arch_card}, `< 5` observations) carry elevated cross-architecture uncertainty (`LIMITED EVIDENCE`).
"""
    (REPORTS_DIR / "gpu_model_card.md").write_text(gpu_card, encoding="utf-8")


if __name__ == "__main__":
    results = run_phase14_evaluation_and_reporting()
    print("CPU CV R2:", round(results["cpu_eval"]["ridge_cv"]["r2_mean"], 4), "MAE:", round(results["cpu_eval"]["ridge_cv"]["mae_mean"], 1))
    print("GPU CV R2:", round(results["gpu_eval"]["ridge_cv"]["r2_mean"], 4), "MAE:", round(results["gpu_eval"]["ridge_cv"]["mae_mean"], 1))
    print("Reports, SVGs, Model Cards, and Reliability Profiles generated successfully.")
