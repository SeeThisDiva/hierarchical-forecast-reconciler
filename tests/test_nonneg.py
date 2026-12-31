"""Phase 4 unit tests for whitened NNLS, restarted FISTA, and KKT optimality."""

from __future__ import annotations

import numpy as np
import scipy.linalg
import scipy.sparse as sp

from reconciler.nonneg import (
    check_kkt_optimality,
    reconcile_nonneg_fista,
    reconcile_nonneg_whitened_nnls,
)
from reconciler.reconcile import (
    estimate_schafer_strimmer_covariance,
    reconcile_mint_cholesky,
)


def _neg_hierarchy(seed: int = 11) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    S_dense = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
        ]
    )
    b_idx = np.array([3, 4, 5, 6, 7], dtype=np.int64)
    a_idx = np.array([0, 1, 2], dtype=np.int64)
    E = rng.normal(0.0, 1.5, size=(8, 40))
    W, _, _ = estimate_schafer_strimmer_covariance(E)
    Y_hat = np.array(
        [
            [4.0, 10.0, -5.0],
            [2.0, 6.0, -2.0],
            [1.0, 4.0, -3.0],
            [-3.0, 3.0, -2.0],
            [2.5, 2.0, -1.0],
            [3.0, 1.0, -1.0],
            [-2.0, 2.0, -1.0],
            [4.0, 2.0, -4.0],
        ],
        dtype=np.float64,
    )
    return sp.csc_matrix(S_dense), b_idx, a_idx, W, Y_hat


def test_whitened_nnls_kkt_and_coherence() -> None:
    S, b_idx, a_idx, W, Y_hat = _neg_hierarchy()
    Y_nnls, stats = reconcile_nonneg_whitened_nnls(
        Y_hat, S, W, b_idx, a_idx, fast_path=False, return_stats=True
    )
    assert np.min(Y_nnls) >= -1.0e-12
    assert float(np.max(np.abs(Y_nnls - S @ Y_nnls[b_idx, :]))) < 1.0e-12
    assert stats.kkt_residual_max is not None and stats.kkt_residual_max < 1.0e-6

    L = np.linalg.cholesky(W)
    A = scipy.linalg.solve_triangular(L, S.toarray(), lower=True)
    u = scipy.linalg.solve_triangular(L, Y_hat[:, 0], lower=True)
    kkt = check_kkt_optimality(A, u, Y_nnls[b_idx, 0], atol=1.0e-6)
    assert kkt["is_optimal"]


def test_fast_path_matches_unconstrained_when_nonneg() -> None:
    S, b_idx, a_idx, W, _ = _neg_hierarchy()
    Y_pos = S @ np.full((5, 3), 25.0)
    Y_unc = reconcile_mint_cholesky(Y_pos, S, W)
    assert np.min(Y_unc) >= 0.0
    Y_nnls, stats = reconcile_nonneg_whitened_nnls(
        Y_pos, S, W, b_idx, a_idx, fast_path=True, return_stats=True
    )
    assert stats.fast_path_cols == 3
    assert np.max(np.abs(Y_nnls - Y_unc)) < 1.0e-10


def test_fista_matches_whitened_nnls_solution_and_coherence() -> None:
    S, b_idx, a_idx, W, Y_hat = _neg_hierarchy()
    Y_nnls, s_nnls = reconcile_nonneg_whitened_nnls(
        Y_hat, S, W, b_idx, a_idx, return_stats=True
    )
    Y_fista, s_fista = reconcile_nonneg_fista(
        Y_hat, S, W, b_idx, a_idx, max_iter=800, tol=1.0e-8, return_stats=True
    )
    assert np.min(Y_fista) >= 0.0
    assert float(np.max(np.abs(Y_fista - S @ Y_fista[b_idx, :]))) < 1.0e-12
    assert float(np.max(np.abs(Y_fista - Y_nnls))) < 1.0e-4
    assert s_fista.objective_mean is not None and s_nnls.objective_mean is not None
    assert abs(s_fista.objective_mean - s_nnls.objective_mean) < 1.0e-3


def test_woodbury_operator_matches_dense_cholesky_exact() -> None:
    from reconciler.reconcile import build_woodbury_precision_operator

    rng = np.random.default_rng(21)
    S, _, _, _, _ = _neg_hierarchy(seed=21)
    E = rng.normal(0.0, 2.0, size=(8, 25))
    # Add dead zero-variance rows to mimic sparse M5 SKUs
    E[5, :] = 0.0
    E[7, :] = 0.0
    W, lam, zero_cnt = estimate_schafer_strimmer_covariance(E, ridge_eps=1.0e-6)
    assert zero_cnt == 2

    op = build_woodbury_precision_operator(E, lam=lam, ridge_eps=1.0e-6)
    assert op is not None
    L = np.linalg.cholesky(W)
    V = rng.normal(size=(8, 5))
    w_inv_dense = scipy.linalg.cho_solve((L, True), V)
    w_inv_wood = op.apply(V)
    rel_apply_err = float(
        np.max(np.abs(w_inv_dense - w_inv_wood) / np.maximum(np.abs(w_inv_dense), 1.0))
    )
    assert rel_apply_err < 1.0e-12

    # Verify 1D apply matches too
    v1 = V[:, 0]
    rel_1d_err = float(
        np.max(np.abs(w_inv_dense[:, 0] - op.apply(v1)) / np.maximum(np.abs(w_inv_dense[:, 0]), 1.0))
    )
    assert rel_1d_err < 1.0e-12

    # Verify exact diagonal of S^T W^{-1} S
    A = scipy.linalg.solve_triangular(L, S.toarray(), lower=True)
    diag_exact = np.sum(A * A, axis=0)
    diag_wood = op.diag_St_Winv_S(S)
    rel_err = float(np.max(np.abs(diag_exact - diag_wood) / np.maximum(diag_exact, 1.0)))
    assert rel_err < 1.0e-10


def test_preconditioned_fista_converges_on_cond_1e10_dead_skus() -> None:
    from reconciler.nonneg import reconcile_nonneg_batch_dual_fista
    from reconciler.profiler import matrix_condition_number
    from reconciler.reconcile import build_woodbury_precision_operator

    rng = np.random.default_rng(33)
    # 12 bottom SKUs, 3 categories, 1 total -> m=16; include huge scale + dead SKUs
    S_dense = np.zeros((16, 12), dtype=np.float64)
    S_dense[0, :] = 1.0
    S_dense[1, :4] = 1.0
    S_dense[2, 4:8] = 1.0
    S_dense[3, 8:] = 1.0
    S_dense[4:, :] = np.eye(12)
    S = sp.csc_matrix(S_dense)
    b_idx = np.arange(4, 16, dtype=np.int64)
    a_idx = np.arange(0, 4, dtype=np.int64)

    E_bot = rng.normal(0.0, 1.0, size=(12, 20))
    E_bot[0, :] *= 2000.0  # huge variance series
    E_bot[10:, :] = 0.0  # dead zero-variance SKUs -> floored at 1e-6
    E = S_dense @ E_bot
    W, lam, _ = estimate_schafer_strimmer_covariance(E, ridge_eps=1.0e-6)
    cond_w = matrix_condition_number(W)
    assert cond_w > 1.0e10

    op = build_woodbury_precision_operator(E, lam=lam, ridge_eps=1.0e-6)
    assert op is not None

    Y_hat = S_dense @ rng.normal(0.5, 2.0, size=(12, 4))
    Y_hat[b_idx[10:], :] = -1.5  # negative forecasts on dead SKUs
    Y_nnls, s_nnls = reconcile_nonneg_whitened_nnls(
        Y_hat, S, W, b_idx, a_idx, ridge_eps=1.0e-6, return_stats=True
    )
    Y_fista, s_fista = reconcile_nonneg_fista(
        Y_hat, S, W, b_idx, a_idx, W_inv_op=op, max_iter=500, tol=1.0e-7,
        ridge_eps=1.0e-6, return_stats=True
    )
    assert np.min(Y_fista) >= -1.0e-12
    assert s_fista.max_coherence_error < 1.0e-10
    assert s_fista.objective_mean is not None and s_nnls.objective_mean is not None
    assert float(np.max(np.abs(Y_fista - Y_nnls))) < 5.0e-3

    # Also verify batched wrapper matches
    Y_batch = reconcile_nonneg_batch_dual_fista(
        Y_hat, S, W, b_idx, a_idx, W_inv_op=op, max_iter=500, tol=1.0e-7
    )
    assert np.min(Y_batch) >= -1.0e-12
    assert float(np.max(np.abs(Y_batch - Y_fista))) < 1.0e-6
