"""
BuildWise-AI — Phase 10: Supervised ML Training Dataset Preparation

Loads production hardware components and empirical benchmark observations,
performs leak-free feature extraction and validation, and outputs separate,
reproducible CPU and GPU regression training datasets.
"""
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd

from experiments.performance_prediction.config import (
    ARCHIVED_BENCHMARKS_CSV,
    ARCHIVED_COMPONENTS_CSV,
    BENCHMARKS_CSV,
    COMPONENTS_CSV,
    CPU_BENCHMARK_METRIC,
    CPU_BENCHMARK_SUITE,
    CPU_EXPANSION_CSV,
    CPU_OUTPUT_COLUMNS,
    CPU_TARGET,
    CPU_TRAINING_CSV,
    GPU_BENCHMARK_METRIC,
    GPU_BENCHMARK_SUITE,
    GPU_EXPANSION_CSV,
    GPU_OUTPUT_COLUMNS,
    GPU_SPECIFICATIONS_CSV,
    GPU_TARGET,
    GPU_TRAINING_CSV,
)
from experiments.performance_prediction.cpu_features import extract_cpu_record_features
from experiments.performance_prediction.gpu_features import extract_gpu_record_features


def prepare_cpu_dataset(
    components_path: Path = COMPONENTS_CSV,
    benchmarks_path: Path = BENCHMARKS_CSV,
    expansion_path: Optional[Path] = CPU_EXPANSION_CSV,
    output_path: Optional[Path] = CPU_TRAINING_CSV,
) -> pd.DataFrame:
    """
    Constructs and saves the derived CPU Cinebench R23 regression training dataset.
    Combines production catalog CPUs with verified external CPU expansion benchmarks.
    """
    comp_frames = [pd.read_csv(components_path)]
    if Path(components_path) == COMPONENTS_CSV and ARCHIVED_COMPONENTS_CSV.is_file():
        comp_frames.append(pd.read_csv(ARCHIVED_COMPONENTS_CSV))
    components_df = pd.concat(comp_frames, ignore_index=True).drop_duplicates(subset=["component_id"], keep="first")

    order_path = ARCHIVED_COMPONENTS_CSV.parent / "historical_component_order.json"
    if Path(components_path) == COMPONENTS_CSV and order_path.is_file():
        order_list = json.loads(order_path.read_text(encoding="utf-8"))
        order_rank = {cid: idx for idx, cid in enumerate(order_list)}
        components_df["_orig_rank"] = components_df["component_id"].astype(str).map(
            lambda cid: order_rank.get(cid, len(order_rank))
        )
        components_df = components_df.sort_values("_orig_rank").drop(columns=["_orig_rank"])

    bench_frames = [pd.read_csv(benchmarks_path)]
    if Path(benchmarks_path) == BENCHMARKS_CSV and ARCHIVED_BENCHMARKS_CSV.is_file():
        bench_frames.append(pd.read_csv(ARCHIVED_BENCHMARKS_CSV))
    benchmarks_df = pd.concat(bench_frames, ignore_index=True).drop_duplicates(subset=["benchmark_id"], keep="first")

    # 1. Filter CPU catalog components
    cpu_comp = components_df[components_df["category"].str.casefold() == "cpu"].copy()
    if cpu_comp.empty:
        raise ValueError("No CPU records found in components catalog")

    # 2. Filter Cinebench R23 Multi-Core benchmark observations
    cpu_bench = benchmarks_df[
        (benchmarks_df["benchmark_suite"].str.strip() == CPU_BENCHMARK_SUITE)
        & (benchmarks_df["benchmark_metric"].str.strip() == CPU_BENCHMARK_METRIC)
    ].copy()

    if cpu_bench.empty:
        raise ValueError(f"No benchmark records found for {CPU_BENCHMARK_SUITE} ({CPU_BENCHMARK_METRIC})")

    # Map benchmarks by component_id
    bench_by_cid = {}
    for _, b in cpu_bench.iterrows():
        cid = str(b["component_id"]).strip()
        bench_by_cid[cid] = b

    # 3. Construct records
    records: List[Dict] = []
    seen_cids = set()
    for _, comp_row in cpu_comp.iterrows():
        cid = str(comp_row["component_id"]).strip()
        if cid not in bench_by_cid:
            # Skip components lacking empirical benchmark targets
            continue

        bench_row = bench_by_cid[cid]
        score_val = float(bench_row["score"])
        if score_val <= 0 or pd.isna(score_val):
            raise ValueError(f"Invalid non-positive benchmark score for {cid}: {score_val}")

        # Extract features
        feat = extract_cpu_record_features(comp_row)
        seen_cids.add(cid)

        record = {
            "component_id": cid,
            "benchmark_id": str(bench_row["benchmark_id"]).strip(),
            "model": str(comp_row.get("model", "")).strip(),
            "group_id": feat["group_id"],
            "cores": feat["cores"],
            "threads": feat["threads"],
            "boost_clock_ghz": feat["boost_clock_ghz"],
            "base_clock_ghz": feat["base_clock_ghz"],
            "tdp_w": feat["tdp_w"],
            "brand": feat["brand"],
            "socket": feat["socket"],
            "ram_type": feat["ram_type"],
            CPU_TARGET: score_val,
        }
        records.append(record)

    # 4. Append verified external CPU expansion benchmarks if available
    if expansion_path is not None and Path(expansion_path).is_file():
        exp_df = pd.read_csv(expansion_path)
        exp_df = exp_df[
            (exp_df["benchmark_suite"].astype(str).str.strip() == CPU_BENCHMARK_SUITE)
            & (exp_df["benchmark_metric"].astype(str).str.strip() == CPU_BENCHMARK_METRIC)
        ]
        for _, exp_row in exp_df.iterrows():
            cid = str(exp_row["component_id"]).strip()
            if cid in seen_cids:
                continue
            score_val = float(exp_row["score"])
            if score_val <= 0 or pd.isna(score_val):
                raise ValueError(f"Invalid non-positive expansion score for {cid}: {score_val}")
            brand = str(exp_row["brand"]).strip()
            socket = str(exp_row["socket"]).strip()
            seen_cids.add(cid)
            records.append({
                "component_id": cid,
                "benchmark_id": str(exp_row["benchmark_id"]).strip(),
                "model": str(exp_row["model"]).strip(),
                "group_id": f"{brand.lower()}_{socket.lower().replace('-', '')}",
                "cores": int(exp_row["cores"]),
                "threads": int(exp_row["threads"]),
                "boost_clock_ghz": float(exp_row["boost_clock_ghz"]),
                "base_clock_ghz": float(exp_row["base_clock_ghz"]) if pd.notna(exp_row["base_clock_ghz"]) else None,
                "tdp_w": float(exp_row["tdp_w"]),
                "brand": brand,
                "socket": socket,
                "ram_type": str(exp_row["ram_type"]).strip(),
                CPU_TARGET: score_val,
            })

    df_cpu = pd.DataFrame(records)[CPU_OUTPUT_COLUMNS]

    # Verification assertions
    assert len(df_cpu) >= 180, f"Expected at least 180 CPU samples, got {len(df_cpu)}"
    assert df_cpu[CPU_TARGET].isnull().sum() == 0, "Null targets detected in CPU dataset"
    assert df_cpu["component_id"].nunique() == len(df_cpu), "Duplicate component_ids in CPU dataset"
    assert df_cpu["benchmark_id"].nunique() == len(df_cpu), "Duplicate benchmark_ids in CPU dataset"

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_cpu.to_csv(output_path, index=False)
        print(f"[dataset_preparation] Successfully prepared CPU dataset ({len(df_cpu)} rows) -> {output_path}")

    return df_cpu


def prepare_gpu_dataset(
    components_path: Path = COMPONENTS_CSV,
    benchmarks_path: Path = BENCHMARKS_CSV,
    specifications_path: Path = GPU_SPECIFICATIONS_CSV,
    expansion_path: Optional[Path] = GPU_EXPANSION_CSV,
    output_path: Optional[Path] = GPU_TRAINING_CSV,
) -> pd.DataFrame:
    """
    Constructs and saves the derived GPU 3DMark Time Spy regression training dataset
    from the canonical GPU specifications and empirical benchmark tables.
    """
    comp_frames = [pd.read_csv(components_path)]
    if Path(components_path) == COMPONENTS_CSV and ARCHIVED_COMPONENTS_CSV.is_file():
        comp_frames.append(pd.read_csv(ARCHIVED_COMPONENTS_CSV))
    components_df = pd.concat(comp_frames, ignore_index=True).drop_duplicates(subset=["component_id"], keep="first")

    order_path = ARCHIVED_COMPONENTS_CSV.parent / "historical_component_order.json"
    if Path(components_path) == COMPONENTS_CSV and order_path.is_file():
        order_list = json.loads(order_path.read_text(encoding="utf-8"))
        order_rank = {cid: idx for idx, cid in enumerate(order_list)}
        components_df["_orig_rank"] = components_df["component_id"].astype(str).map(
            lambda cid: order_rank.get(cid, len(order_rank))
        )
        components_df = components_df.sort_values("_orig_rank").drop(columns=["_orig_rank"])

    bench_frames = [pd.read_csv(benchmarks_path)]
    if Path(benchmarks_path) == BENCHMARKS_CSV and ARCHIVED_BENCHMARKS_CSV.is_file():
        bench_frames.append(pd.read_csv(ARCHIVED_BENCHMARKS_CSV))
    benchmarks_df = pd.concat(bench_frames, ignore_index=True).drop_duplicates(subset=["benchmark_id"], keep="first")
    specs_df = pd.read_csv(specifications_path)

    # 1. Filter GPU components
    gpu_comp = components_df[components_df["category"].str.casefold() == "gpu"].copy()
    if gpu_comp.empty:
        raise ValueError("No GPU records found in components catalog")

    # 2. Filter 3DMark Time Spy Graphics observations
    gpu_bench = benchmarks_df[
        (benchmarks_df["benchmark_suite"].str.strip() == GPU_BENCHMARK_SUITE)
        & (benchmarks_df["benchmark_metric"].str.strip() == GPU_BENCHMARK_METRIC)
    ].copy()

    if gpu_bench.empty:
        raise ValueError(f"No benchmark records found for {GPU_BENCHMARK_SUITE} ({GPU_BENCHMARK_METRIC})")

    # Map benchmarks and canonical GPU specifications by component_id
    bench_by_cid = {str(b["component_id"]).strip(): b for _, b in gpu_bench.iterrows()}
    specs_by_cid = {
        str(row["component_id"]).strip(): row.dropna().to_dict()
        for _, row in specs_df.iterrows()
    }

    # 3. Construct records
    records: List[Dict] = []
    seen_cids = set()
    comp_by_cid = {str(c["component_id"]).strip(): c for _, c in gpu_comp.iterrows()}

    for cid, bench_row in bench_by_cid.items():
        if cid not in comp_by_cid:
            raise KeyError(f"GPU benchmark references unknown catalog component_id: {cid}")

        comp_row = comp_by_cid[cid]
        spec_row = specs_by_cid.get(cid, {})

        score_val = float(bench_row["score"])
        if score_val <= 0 or pd.isna(score_val):
            raise ValueError(f"Invalid non-positive benchmark score for {cid}: {score_val}")

        # Extract features using canonical GPU specification record
        feat = extract_gpu_record_features(
            component_row=comp_row,
            enrichment_map=spec_row,
            family_group_row=spec_row,
        )
        seen_cids.add(cid)

        record = {
            "component_id": cid,
            "benchmark_id": str(bench_row["benchmark_id"]).strip(),
            "brand": str(comp_row.get("brand", "")).strip(),
            "model": str(comp_row.get("model", "")).strip(),
            "base_die_group_id": feat["base_die_group_id"],
            "sku_group_id": feat["sku_group_id"],
            "group_id": feat["group_id"],
            "vram_gb": feat["vram_gb"],
            "memory_bus_width_bits": feat["memory_bus_width_bits"],
            "memory_bandwidth_gbps": feat["memory_bandwidth_gbps"],
            "base_clock_mhz": feat["base_clock_mhz"],
            "boost_clock_mhz": feat["boost_clock_mhz"],
            "board_power_w": feat["board_power_w"],
            "architecture": feat["architecture"],
            "chipmaker": feat["chipmaker"],
            "memory_type": feat["memory_type"],
            GPU_TARGET: score_val,
        }
        records.append(record)

    # 4. Append verified external GPU expansion benchmarks if available
    if expansion_path is not None and Path(expansion_path).is_file():
        exp_df = pd.read_csv(expansion_path)
        exp_df = exp_df[
            (exp_df["benchmark_suite"].astype(str).str.strip() == GPU_BENCHMARK_SUITE)
            & (exp_df["benchmark_metric"].astype(str).str.strip() == GPU_BENCHMARK_METRIC)
        ]
        for _, exp_row in exp_df.iterrows():
            cid = str(exp_row["component_id"]).strip()
            if cid in seen_cids:
                continue
            score_val = float(exp_row["score"])
            if score_val <= 0 or pd.isna(score_val):
                raise ValueError(f"Invalid non-positive expansion score for {cid}: {score_val}")
            seen_cids.add(cid)
            records.append({
                "component_id": cid,
                "benchmark_id": str(exp_row["benchmark_id"]).strip(),
                "brand": str(exp_row["brand"]).strip(),
                "model": str(exp_row["model"]).strip(),
                "base_die_group_id": str(exp_row["base_die_group_id"]).strip(),
                "sku_group_id": str(exp_row["sku_group_id"]).strip(),
                "group_id": str(exp_row["group_id"]).strip(),
                "vram_gb": float(exp_row["vram_gb"]),
                "memory_bus_width_bits": int(exp_row["memory_bus_width_bits"]),
                "memory_bandwidth_gbps": float(exp_row["memory_bandwidth_gbps"]),
                "base_clock_mhz": float(exp_row["base_clock_mhz"]),
                "boost_clock_mhz": float(exp_row["boost_clock_mhz"]),
                "board_power_w": float(exp_row["board_power_w"]),
                "architecture": str(exp_row["architecture"]).strip(),
                "chipmaker": str(exp_row["chipmaker"]).strip(),
                "memory_type": str(exp_row["memory_type"]).strip(),
                GPU_TARGET: score_val,
            })

    df_gpu = pd.DataFrame(records)[GPU_OUTPUT_COLUMNS]

    # Verification assertions
    assert len(df_gpu) >= 57, f"Expected at least 57 GPU samples, got {len(df_gpu)}"
    assert df_gpu[GPU_TARGET].isnull().sum() == 0, "Null targets detected in GPU dataset"
    assert df_gpu["component_id"].nunique() == len(df_gpu), "Duplicate component_ids in GPU dataset"
    assert df_gpu["benchmark_id"].nunique() == len(df_gpu), "Duplicate benchmark_ids in GPU dataset"

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_gpu.to_csv(output_path, index=False)
        print(f"[dataset_preparation] Successfully prepared GPU dataset ({len(df_gpu)} rows) -> {output_path}")

    return df_gpu


def prepare_all_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Prepares and saves both CPU and GPU regression datasets."""
    df_cpu = prepare_cpu_dataset()
    df_gpu = prepare_gpu_dataset()
    return df_cpu, df_gpu


if __name__ == "__main__":
    df_c, df_g = prepare_all_datasets()
    print("CPU Dataset Info:")
    print(df_c.info())
    print("\nGPU Dataset Info:")
    print(df_g.info())
