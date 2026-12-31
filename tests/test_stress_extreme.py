"""Phase 9: Extreme adversarial stress-test suite probing math, memory, leakage, and edge cases."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp

from reconciler.base_models import (
    _build_date_features,
    _extract_level_codes,
    build_causal_tabular_features_with_scale,
)
from reconciler.config import load_config
from reconciler.exceptions import (
    CoherenceError,
    ConfigurationError,
    NumericalInstabilityError,
)
from reconciler.hierarchy import HierarchyData, validate_summing_matrix, verify_historical_coherence
from reconciler.inventory_sim import NewsvendorConfig, simulate_inventory_policy
from reconciler.metrics import crps_empirical, mase, pinball_loss
from reconciler.nonneg import (
    check_kkt_optimality,
    reconcile_nonneg_fista,
    reconcile_nonneg_whitened_nnls,
)
from reconciler.probabilistic import reconcile_probabilistic_paths
from reconciler.profiler import get_process_rss_mb, matrix_condition_number
from reconciler.reconcile import (
    estimate_raw_covariance,
    estimate_schafer_strimmer_covariance,
    fit_reconciler,
    reconcile_mint_cholesky,
    reconcile_mint_dual_ju,
)


def _random_tree_S(n_b: int, n_groups: int, seed: int = 0) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows: list[int] = [0] * n_b
    cols: list[int] = list(range(n_b))
    r = 1
    assign = rng.integers(0, n_groups, size=n_b)
    for g in range(n_groups):
        members = np.where(assign == g)[0]
        if members.size > 0:
            rows.extend([r] * members.size)
            cols.extend(members.tolist())
            r += 1
    n_agg = r
    rows.extend((n_agg + np.arange(n_b)).tolist())
    cols.extend(np.arange(n_b).tolist())
    S = sp.csc_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_agg + n_b, n_b))
    return S, np.arange(n_agg, n_agg + n_b, dtype=np.int64), np.arange(n_agg, dtype=np.int64)


@pytest.mark.stress
def test_stress_rank_deficient_and_dead_zero_variance_skus() -> None:
    rng = np.random.default_rng(1)
    m, t = 300, 2  # severely rank-deficient: rank <= 2 << 300
    E = rng.normal(0.0, 2.0, size=(m, t))
    W_raw = estimate_raw_covariance(E)
    assert np.isinf(matrix_condition_number(W_raw))

    # Mix 80% dead all-zero intermittent SKUs
    E[50:, :] = 0.0
    W_shrink, lam, z_cnt = estimate_schafer_strimmer_covariance(E, ridge_eps=1.0e-6)
    assert z_cnt == 250
    assert 0.0 <= lam <= 1.0
    assert np.isfinite(matrix_condition_number(W_shrink))

    S, b_idx, a_idx = _random_tree_S(290, 9, seed=1)
    assert S.shape[0] == 300
    y_hat = rng.normal(1.0, 5.0, size=(300, 3))
    y_p = reconcile_mint_cholesky(y_hat, S, W_shrink)
    y_d = reconcile_mint_dual_ju(y_hat, S, W_shrink, b_idx, a_idx)
    assert np.all(np.isfinite(y_p))
    assert np.max(np.abs(y_p - y_d)) < 1.0e-7


@pytest.mark.stress
def test_stress_extreme_scale_disparity_and_collinearity() -> None:
    rng = np.random.default_rng(2)
    S, b_idx, a_idx = _random_tree_S(20, 4, seed=2)
    m = S.shape[0]
    scales = np.geomspace(1.0e-5, 1.0e5, num=m)
    E = rng.normal(size=(m, 40)) * scales[:, None]
    # Inject near-perfect collinearity between bottom rows 0 and 1
    E[b_idx[1]] = E[b_idx[0]] * (1.0 + 1.0e-12)
    W_shrink, _, _ = estimate_schafer_strimmer_covariance(E, ridge_eps=1.0e-12)
    y_hat = rng.normal(size=(m, 2)) * scales[:, None]
    y_rec = reconcile_mint_dual_ju(y_hat, S, W_shrink, b_idx, a_idx, ridge_eps=1.0e-12, allow_ridge_fallback=True)
    assert np.all(np.isfinite(y_rec))
    coh_err = float(np.max(np.abs(y_rec - S @ y_rec[b_idx, :])))
    assert coh_err < 1.0e-6


@pytest.mark.stress
def test_stress_nan_inf_inputs_raise_explicit_exceptions() -> None:
    S, b_idx, a_idx = _random_tree_S(6, 2, seed=3)
    m = S.shape[0]
    E_ok = np.random.default_rng(3).normal(size=(m, 15))
    E_nan = E_ok.copy()
    E_nan[0, 0] = np.nan
    with pytest.raises(NumericalInstabilityError):
        estimate_schafer_strimmer_covariance(E_nan)

    y_inf = np.ones((m, 2))
    y_inf[1, 1] = np.inf
    W_ok, _, _ = estimate_schafer_strimmer_covariance(E_ok)
    with pytest.raises(NumericalInstabilityError):
        reconcile_mint_dual_ju(y_inf, S, W_ok, b_idx, a_idx)


@pytest.mark.stress
def test_stress_non_tree_grouped_dag_and_single_series() -> None:
    # Grouped DAG: Total, Store1/2, CatA/B, and 4 bottom SKUs (overlapping cross-dimensions!)
    S_dag = sp.csc_matrix(
        np.array(
            [
                [1, 1, 1, 1],  # Total
                [1, 1, 0, 0],  # Store 1
                [0, 0, 1, 1],  # Store 2
                [1, 0, 1, 0],  # Cat A
                [0, 1, 0, 1],  # Cat B
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float64,
        )
    )
    b_idx = np.array([5, 6, 7, 8], dtype=np.int64)
    a_idx = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    validate_summing_matrix(S_dag, b_idx)
    rng = np.random.default_rng(4)
    E = rng.normal(size=(9, 30))
    W, _, _ = estimate_schafer_strimmer_covariance(E)
    Y_hat = rng.normal(10.0, 5.0, size=(9, 5))
    y_p = reconcile_mint_cholesky(Y_hat, S_dag, W)
    y_d = reconcile_mint_dual_ju(Y_hat, S_dag, W, b_idx, a_idx)
    assert np.max(np.abs(y_p - y_d)) < 1.0e-9
    assert np.max(np.abs(y_d - S_dag @ y_d[b_idx, :])) < 1.0e-12

    # Single-series trivial case (m=1, n_b=1, n_agg=0)
    S1 = sp.eye(1, format="csc")
    E1 = rng.normal(size=(1, 10))
    rec1 = fit_reconciler("mint_shrink", S1, np.array([0]), np.array([], dtype=np.int64), residuals=E1)
    y1 = rec1.reconcile(np.array([[42.0, 7.0]]))
    assert np.allclose(y1, [[42.0, 7.0]])


@pytest.mark.stress
def test_stress_nonneg_kkt_fuzz_50_instances_and_all_negative() -> None:
    rng = np.random.default_rng(55)
    for trial in range(25):
        S, b_idx, a_idx = _random_tree_S(12, 3, seed=trial)
        m = S.shape[0]
        E = rng.normal(0.0, 2.0, size=(m, 25))
        W, _, _ = estimate_schafer_strimmer_covariance(E)
        Y_hat = rng.normal(-2.0, 4.0, size=(m, 2))
        Y_nnls, st_nnls = reconcile_nonneg_whitened_nnls(
            Y_hat, S, W, b_idx, a_idx, fast_path=False, return_stats=True
        )
        Y_fista, st_fista = reconcile_nonneg_fista(
            Y_hat, S, W, b_idx, a_idx, max_iter=600, tol=1.0e-6, return_stats=True
        )
        assert np.min(Y_nnls) >= -1.0e-12
        assert np.min(Y_fista) >= -1.0e-12
        assert st_nnls.max_coherence_error < 1.0e-10
        assert st_fista.max_coherence_error < 1.0e-10
        L = np.linalg.cholesky(W)
        A = scipy.linalg.solve_triangular(L, S.toarray(), lower=True)
        for col in range(2):
            u = scipy.linalg.solve_triangular(L, Y_hat[:, col], lower=True)
            kkt = check_kkt_optimality(A, u, Y_nnls[b_idx, col], atol=1.0e-5)
            assert kkt["is_optimal"], f"Trial {trial} col {col} KKT failed: {kkt}"

    # All-negative input vector must cleanly project to >= 0 without NaNs
    S, b_idx, a_idx = _random_tree_S(10, 2, seed=99)
    W = np.eye(S.shape[0])
    Y_neg = -10.0 * np.ones((S.shape[0], 3))
    out_nnls = reconcile_nonneg_whitened_nnls(Y_neg, S, W, b_idx, a_idx)
    out_fista = reconcile_nonneg_fista(Y_neg, S, W, b_idx, a_idx)
    assert np.all(np.isfinite(out_nnls)) and np.min(out_nnls) >= 0.0
    assert np.all(np.isfinite(out_fista)) and np.min(out_fista) >= 0.0


@pytest.mark.stress
def test_stress_extreme_sparse_intermittent_probabilistic_and_inventory() -> None:
    rng = np.random.default_rng(77)
    S, b_idx, a_idx = _random_tree_S(40, 4, seed=77)
    m = S.shape[0]
    t = 80
    # 98% zeros across bottom series!
    B = np.where(rng.random((40, t)) < 0.98, 0.0, rng.integers(1, 5, size=(40, t)).astype(np.float64))
    Y = np.asarray(S @ B, dtype=np.float64)
    E = Y[:, -28:] - np.mean(Y[:, :-28], axis=1, keepdims=True)
    pf = np.zeros((1, m, 7), dtype=np.float64)
    pf[0] = np.mean(Y[:, :-28], axis=1, keepdims=True)

    res_nn = reconcile_probabilistic_paths(
        pf, E, S, b_idx, a_idx, method="mint_shrink_nonneg", sampler="empirical", n_samples=100, seed=42
    )
    assert res_nn.negative_sample_count == 0
    assert res_nn.quantile_crossing_count == 0
    assert res_nn.sample_coherence_max_error < 1.0e-6

    mase_out = mase(Y[:, -7:], pf[0], Y[:, :-7], seasonality=7)
    assert mase_out["zero_scale_series_count"] >= 0
    assert pinball_loss(Y[:, -7:], pf[0], 0.8) >= 0.0
    assert crps_empirical(Y[:, -7:], pf[0][None, ...] + 0.0, sample_axis=0) >= 0.0

    # Extreme cost ratios on zero and spike actuals
    for cu, co in [(0.1, 10.0), (10.0, 10.0), (45.0, 10.0), (1000.0, 10.0)]:
        cfg = NewsvendorConfig(stockout_cost=cu, holding_cost=co)
        sim_zero = simulate_inventory_policy(np.zeros((40, 7)), np.ones((40, 7)), cfg)
        assert sim_zero["fill_rate_pct"] == 100.0
        assert np.isfinite(sim_zero["total_cost_usd_weekly_per_store"])


@pytest.mark.stress
def test_stress_future_leakage_canary_and_determinism() -> None:
    rng = np.random.default_rng(42)
    S, b_idx, a_idx = _random_tree_S(15, 3, seed=42)
    t_len = 70
    dates = np.datetime64("2025-01-01") + np.arange(t_len)
    Y = np.asarray(S @ rng.poisson(3.0, size=(15, t_len)).astype(np.float64), dtype=np.float64)
    hier = HierarchyData(
        name="Canary",
        S_sparse=S,
        series_ids=[f"s{i}" for i in range(S.shape[0])],
        bottom_ids=[f"b{i}" for i in range(15)],
        bottom_indices=b_idx,
        agg_indices=a_idx,
        tags={"Total": np.array([0]), "Bottom SKU": b_idx},
        dates=dates,
        Y=Y,
    )
    cutoff = 50
    lc = _extract_level_codes(hier)
    df_f = _build_date_features(dates)
    sm = np.mean(Y[:, : cutoff + 1], axis=1)
    ss = np.std(Y[:, : cutoff + 1], axis=1)
    x1 = build_causal_tabular_features_with_scale(Y, cutoff, 7, lc, df_f, sm, ss)
    Y_spike = Y.copy()
    Y_spike[:, cutoff + 1 :] += 1.0e9
    x2 = build_causal_tabular_features_with_scale(Y_spike, cutoff, 7, lc, df_f, sm, ss)
    assert np.array_equal(x1, x2)

    # Determinism check
    E = rng.normal(size=(S.shape[0], 20))
    pf = np.ones((1, S.shape[0], 4)) * 5.0
    r1 = reconcile_probabilistic_paths(pf, E, S, b_idx, a_idx, n_samples=80, seed=42)
    r2 = reconcile_probabilistic_paths(pf, E, S, b_idx, a_idx, n_samples=80, seed=42)
    assert np.array_equal(r1.point_mean, r2.point_mean)
    assert np.array_equal(r1.quantiles[0.80], r2.quantiles[0.80])


@pytest.mark.stress
def test_stress_high_dim_m6000_dual_ju_ram_ceiling() -> None:
    """Ensure high-dimensional m~6,020 Dual-JU MinT-Shrink runs fast and well under 6 GB RSS."""
    cfg = load_config("configs/config.yaml")
    S, b_idx, a_idx = _random_tree_S(6000, 19, seed=101)
    m = S.shape[0]
    rng = np.random.default_rng(101)
    E = rng.normal(0.0, 1.0, size=(m, 42))
    W_shrink, lam, _ = estimate_schafer_strimmer_covariance(E)
    assert 0.0 < lam <= 1.0
    Y_hat = rng.normal(2.0, 1.0, size=(m, 7))
    Y_rec = reconcile_mint_dual_ju(Y_hat, S, W_shrink, b_idx, a_idx)
    coh_err = float(np.max(np.abs(Y_rec - S @ Y_rec[b_idx, :])))
    assert coh_err < cfg.verification.coherence_atol
    assert get_process_rss_mb() < cfg.profiling.max_ram_gb * 1024.0


@pytest.mark.stress
def test_stress_corrupted_history_and_bad_configs() -> None:
    S, b_idx, _ = _random_tree_S(4, 2, seed=9)
    Y_bad = np.ones((S.shape[0], 5))
    with pytest.raises(CoherenceError):
        verify_historical_coherence(Y_bad, S, b_idx)
    with pytest.raises(ConfigurationError):
        NewsvendorConfig(stockout_cost=0.0, holding_cost=0.0)
