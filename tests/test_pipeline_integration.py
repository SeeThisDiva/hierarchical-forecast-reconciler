"""Integration tests covering M5 cached Parquet load, plotting, profiler, metrics, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from reconciler.hierarchy import HierarchyData, load_m5_hierarchy
from reconciler.metrics import evaluate_by_level
from reconciler.plotting import generate_all_figures
from reconciler.profiler import (
    benchmark_latency,
    matrix_condition_number,
    profile_block,
    save_phase_metrics,
)


def test_profiler_utilities_and_save_json(tmp_path: Path) -> None:
    with profile_block("noop_block", max_ram_gb=16.0) as p:
        _ = np.arange(1000).sum()
    assert p.elapsed_ms >= 0.0
    assert p.peak_ram_mb > 0.0

    lat = benchmark_latency(lambda: np.eye(20) @ np.ones((20, 2)), n_runs=4, warmup_runs=1)
    assert lat["n_runs"] == 4
    assert lat["p99_ms"] >= lat["p50_ms"] >= 0.0

    assert np.isfinite(matrix_condition_number(np.diag([1.0, 4.0]), symmetric=True))
    assert np.isfinite(matrix_condition_number(np.array([[2.0, 1.0], [0.0, 3.0]]), symmetric=False))
    assert np.isinf(matrix_condition_number(np.zeros((3, 3)), symmetric=True))
    assert np.isinf(matrix_condition_number(np.array([[np.nan, 0.0], [0.0, 1.0]]), symmetric=True))

    out_path = save_phase_metrics(
        99, {"inf_val": float("inf"), "nan_val": float("nan"), "ok": np.float64(1.5)}, tmp_path
    )
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["phase"] == 99
    assert parsed["metrics"]["inf_val"] == "inf"
    assert parsed["metrics"]["nan_val"] == "NaN"
    assert parsed["metrics"]["ok"] == 1.5


def test_evaluate_by_level_with_quantiles_and_samples() -> None:
    rng = np.random.default_rng(12)
    S_dense = np.array(
        [
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )
    b_idx = np.array([1, 2], dtype=np.int64)
    a_idx = np.array([0], dtype=np.int64)
    B_tr = np.vstack([np.zeros(30), rng.integers(1, 5, size=30).astype(np.float64)])
    Y_tr = S_dense @ B_tr
    dates = np.datetime64("2025-01-01") + np.arange(37)
    hier = HierarchyData(
        name="EvalToy",
        S_sparse=sp.csc_matrix(S_dense),
        series_ids=["Total", "S0", "S1"],
        bottom_ids=["S0", "S1"],
        bottom_indices=b_idx,
        agg_indices=a_idx,
        tags={"Total": np.array([0]), "Bottom SKU": b_idx},
        dates=dates,
        Y=np.hstack([Y_tr, S_dense @ np.ones((2, 7))]),
    )
    yt = np.ones((3, 7))
    yp = np.ones((3, 7)) * 0.9
    q_preds = {0.10: yp - 0.5, 0.50: yp, 0.80: yp + 0.3, 0.90: yp + 0.7}
    samples = rng.normal(1.0, 0.3, size=(20, 3, 7))
    rows = evaluate_by_level(
        yt, yp, Y_tr, hier, quantile_preds=q_preds, samples=samples, sample_axis=0, seasonality=7
    )
    levels = {r["level"] for r in rows}
    assert "Total" in levels
    assert "Bottom SKU" in levels
    assert "Bottom SKU (Intermittent >50% zeros)" in levels
    assert "Bottom SKU (Smooth <=50% zeros)" in levels
    assert all(r["crps_mean"] is not None for r in rows)
    assert all(r["pinball_mean"] is not None for r in rows)


def test_plotting_generate_all_figures(tmp_path: Path) -> None:
    summary = {
        "scale_label": "Test Hierarchy",
        "phase4_scale": {
            "coherence_audit_rows": [
                {"method": "Base (Raw)", "max_coherence_error": 12.5, "negative_count": 4},
                {"method": "MinT-Shrink + FISTA Non-Neg", "max_coherence_error": 0.0, "negative_count": 0},
            ],
            "solver_benchmarks": [
                {
                    "m": 199,
                    "primal_cholesky_p50_ms": 7.8,
                    "dual_ju_p50_ms": 0.07,
                    "naive_inv_p50_ms": 546.0,
                    "peak_ram_mb": 320.0,
                },
                {
                    "m": 3060,
                    "primal_cholesky_p50_ms": 2950.0,
                    "dual_ju_p50_ms": 0.64,
                    "naive_inv_p50_ms": None,
                    "peak_ram_mb": 990.0,
                },
                {
                    "m": 6131,
                    "primal_cholesky_p50_ms": None,
                    "dual_ju_p50_ms": 1.36,
                    "naive_inv_p50_ms": None,
                    "peak_ram_mb": 3400.0,
                },
            ],
        },
        "phase6_metrics": {
            "comparison_by_method": {
                "Base (Un-reconciled)": [
                    {"level": "Total", "mase_mean": 1.1, "pinball_mean": 20.0},
                    {"level": "Bottom SKU", "mase_mean": 1.0, "pinball_mean": 0.5},
                ],
                "Bottom-Up": [
                    {"level": "Total", "mase_mean": 1.05, "pinball_mean": 18.0},
                    {"level": "Bottom SKU", "mase_mean": 0.98, "pinball_mean": 0.48},
                ],
                "MinT-Shrink + Non-Negative": [
                    {"level": "Total", "mase_mean": 0.95, "pinball_mean": 16.5},
                    {"level": "Bottom SKU", "mase_mean": 0.94, "pinball_mean": 0.45},
                ],
            }
        },
        "phase7_inventory": {
            "policy_comparison": [
                {
                    "policy": "Base (P80)",
                    "stockout_cost_usd_weekly_per_store": 12000.0,
                    "holding_cost_usd_weekly_per_store": 8000.0,
                },
                {
                    "policy": "MinT-Shrink + NN (P80)",
                    "stockout_cost_usd_weekly_per_store": 10500.0,
                    "holding_cost_usd_weekly_per_store": 7500.0,
                },
            ],
            "sensitivity_sweep": [
                {"policy": "Base (P80)", "cost_ratio": 2.0, "weekly_cost_usd_per_store": 15000.0},
                {"policy": "Base (P80)", "cost_ratio": 4.5, "weekly_cost_usd_per_store": 20000.0},
                {"policy": "MinT-Shrink + NN (P80)", "cost_ratio": 2.0, "weekly_cost_usd_per_store": 13500.0},
                {"policy": "MinT-Shrink + NN (P80)", "cost_ratio": 4.5, "weekly_cost_usd_per_store": 18000.0},
            ],
        },
    }
    paths = generate_all_figures(summary, figures_dir=tmp_path)
    assert len(paths) == 4
    for p in paths:
        assert Path(p).is_file() and Path(p).stat().st_size > 1000


def test_load_m5_ca1_cached_parquet() -> None:
    proc = Path("data/processed/m5/sales_CA_1.parquet")
    if not proc.exists():
        pytest.skip("M5 CA_1 parquet not cached yet")
    hier = load_m5_hierarchy("data/raw/m5", "data/processed/m5", ("CA_1",), min_days_tail=90)
    assert hier.m == 3060
    assert hier.n_bottom == 3049
    assert hier.n_periods == 90
    assert np.max(np.abs(hier.Y - hier.S_sparse @ hier.Y[hier.bottom_indices, :])) == 0.0
