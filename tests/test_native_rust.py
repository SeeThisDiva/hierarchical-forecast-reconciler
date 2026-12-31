"""Parity and performance tests for the compiled Rust native acceleration kernels."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from reconciler._native import (
    crps_empirical_fast,
    fista_diag_nonneg_batch_rust,
    has_native_rust_backend,
    newsvendor_cost_fast,
)
from reconciler.inventory_sim import NewsvendorConfig, simulate_inventory_policy
from reconciler.metrics import crps_empirical


@pytest.mark.skipif(not has_native_rust_backend(), reason="Rust native cdylib not built")
def test_rust_crps_matches_numpy_exact() -> None:
    rng = np.random.default_rng(42)
    y = rng.normal(12.0, 4.0, size=(30, 7))
    samples = rng.normal(11.5, 4.5, size=(200, 30, 7))
    py_val = crps_empirical(y, samples, sample_axis=0)
    rs_val = crps_empirical_fast(y, samples, sample_axis=0)
    assert abs(py_val - rs_val) < 1.0e-12


@pytest.mark.skipif(not has_native_rust_backend(), reason="Rust native cdylib not built")
def test_rust_newsvendor_matches_numpy_exact() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 20, size=(50, 7)).astype(np.float64)
    q = rng.normal(8.0, 5.0, size=(50, 7))
    cfg = NewsvendorConfig(stockout_cost=45.0, holding_cost=10.0)
    py_res = simulate_inventory_policy(y, q, cfg)
    rs_res = newsvendor_cost_fast(y, q, cfg)
    assert abs(py_res["stockout_units_total"] - rs_res["stockout_units"]) < 1.0e-9
    assert abs(py_res["overstock_units_total"] - rs_res["overstock_units"]) < 1.0e-9
    assert abs(py_res["total_cost_usd_total"] - rs_res["total_cost_usd"]) < 1.0e-6


@pytest.mark.skipif(not has_native_rust_backend(), reason="Rust native cdylib not built")
def test_rust_fista_diag_nonneg_coherence_and_positivity() -> None:
    S_dense = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    S_csr = sp.csr_matrix(S_dense)
    inv_w = 1.0 / np.asarray(S_dense.sum(axis=1))
    Y_hat = np.array(
        [
            [4.0, -3.0],
            [2.0, -2.0],
            [1.0, -1.0],
            [-2.0, -1.0],
            [3.0, -4.0],
            [2.5, 1.0],
        ]
    )
    # Spectral norm upper bound of S^T diag(inv_w) S
    q_mat = S_dense.T @ np.diag(inv_w) @ S_dense
    lip = float(np.linalg.eigvalsh(q_mat)[-1]) * 1.05
    b_sol = fista_diag_nonneg_batch_rust(Y_hat, S_csr, inv_w, step_size=1.0 / lip, max_iter=500, tol=1.0e-8)
    assert np.min(b_sol) >= 0.0
    assert np.all(np.isfinite(b_sol))
    y_rec = S_dense @ b_sol
    assert float(np.max(np.abs(y_rec - S_dense @ y_rec[3:, :]))) < 1.0e-12
    assert float(np.min(y_rec)) >= 0.0
