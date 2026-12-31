"""Phase 4: Non-negative hierarchical reconciliation via whitened NNLS and restarted FISTA."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.sparse as sp

from reconciler.exceptions import NumericalInstabilityError
from reconciler.reconcile import (
    _as_2d_forecast,
    _cholesky_with_diagnostics,
    _to_sparse_csc,
    reconcile_mint_dual_ju,
)


@dataclass
class NonNegSolveStats:
    solver: str
    elapsed_ms: float
    fast_path_cols: int
    total_cols: int
    min_value: float
    max_coherence_error: float
    iterations_max: int = 0
    objective_mean: float | None = None
    kkt_residual_max: float | None = None


def check_kkt_optimality(
    A: np.ndarray,
    u: np.ndarray,
    b: np.ndarray,
    atol: float = 1.0e-5,
) -> dict[str, float | bool]:
    """Check KKT optimality conditions for min_{b >= 0} 0.5 ||A b - u||_2^2."""
    b_arr = np.asarray(b, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    grad = A.T @ (A @ b_arr - u_arr)
    primal_viol = float(max(0.0, -np.min(b_arr)))
    dual_viol = float(max(0.0, -np.min(grad)))
    comp_viol = float(np.max(np.abs(b_arr * grad)))
    max_viol = max(primal_viol, dual_viol, comp_viol)
    scale = max(1.0, float(np.max(np.abs(grad))))
    return {
        "primal_violation": primal_viol,
        "dual_violation": dual_viol,
        "complementarity_violation": comp_viol,
        "max_violation": max_viol,
        "relative_max_violation": max_viol / scale,
        "is_optimal": bool(primal_viol <= atol and dual_viol <= atol * scale and comp_viol <= atol * scale),
    }


def _infer_bottom_and_agg(
    S_csc: sp.csc_matrix,
    bottom_indices: np.ndarray | None,
    agg_indices: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if bottom_indices is None:
        m, n_b = S_csc.shape
        b_idx = np.arange(m - n_b, m, dtype=np.int64)
    else:
        b_idx = np.asarray(bottom_indices, dtype=np.int64)
    if agg_indices is None:
        b_set = set(b_idx.tolist())
        a_idx = np.asarray([i for i in range(S_csc.shape[0]) if i not in b_set], dtype=np.int64)
    else:
        a_idx = np.asarray(agg_indices, dtype=np.int64)
    return b_idx, a_idx


def reconcile_nonneg_whitened_nnls(
    Y_hat: np.ndarray,
    S: sp.spmatrix | np.ndarray,
    W: np.ndarray,
    bottom_indices: np.ndarray | None = None,
    agg_indices: np.ndarray | None = None,
    L_factor: np.ndarray | None = None,
    A_whitened: np.ndarray | None = None,
    ridge_eps: float = 1.0e-6,
    fast_path: bool = True,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, NonNegSolveStats]:
    """Exact non-negative MinT via whitened NNLS: min_{b >= 0} ||L^{-1}(y_hat - S b)||_2^2.

    Uses ``scipy.linalg.solve_triangular`` + ``scipy.optimize.nnls`` (zero explicit inverses).
    When ``fast_path=True``, columns whose unconstrained MinT bottom solution is already
    non-negative bypass NNLS with exact optimality.
    """
    t0 = time.perf_counter()
    Y2, was_1d = _as_2d_forecast(Y_hat)
    S_csc = _to_sparse_csc(S)
    b_idx, a_idx = _infer_bottom_and_agg(S_csc, bottom_indices, agg_indices)
    n_b = S_csc.shape[1]
    k = Y2.shape[1]

    b_tilde = np.empty((n_b, k), dtype=np.float64)
    active_cols = np.arange(k, dtype=np.int64)
    fast_cols = 0

    if fast_path:
        Y_unc = reconcile_mint_dual_ju(
            Y2, S_csc, W, b_idx, a_idx, ridge_eps=ridge_eps, allow_ridge_fallback=True
        )
        b_unc = Y_unc[b_idx, :]
        ok_mask = np.min(b_unc, axis=0) >= -1.0e-12
        if np.any(ok_mask):
            b_tilde[:, ok_mask] = np.maximum(0.0, b_unc[:, ok_mask])
            fast_cols = int(np.sum(ok_mask))
        active_cols = np.where(~ok_mask)[0]

    kkt_max: float | None = None
    obj_vals: list[float] = []

    if active_cols.size > 0:
        if L_factor is None:
            L, _ = _cholesky_with_diagnostics(W, ridge_eps=ridge_eps, allow_ridge_fallback=True)
        else:
            L = np.asarray(L_factor, dtype=np.float64)

        if A_whitened is None:
            A = scipy.linalg.solve_triangular(L, S_csc.toarray(), lower=True, check_finite=False)
        else:
            A = np.asarray(A_whitened, dtype=np.float64)

        U = scipy.linalg.solve_triangular(L, Y2[:, active_cols], lower=True, check_finite=False)
        kkt_list: list[float] = []
        for pos, col in enumerate(active_cols):
            u_col = U[:, pos]
            b_sol, rnorm = scipy.optimize.nnls(A, u_col)
            b_tilde[:, col] = b_sol
            obj_vals.append(0.5 * float(rnorm * rnorm))
            if return_stats:
                kkt_list.append(float(check_kkt_optimality(A, u_col, b_sol)["relative_max_violation"]))
        if kkt_list:
            kkt_max = float(max(kkt_list))
    elif return_stats:
        kkt_max = 0.0

    Y_tilde = np.asarray(S_csc @ b_tilde, dtype=np.float64)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out = Y_tilde[:, 0] if was_1d else Y_tilde
    if not return_stats:
        return out

    coh_err = float(np.max(np.abs(Y_tilde - S_csc @ Y_tilde[b_idx, :])))
    stats = NonNegSolveStats(
        solver="whitened_nnls",
        elapsed_ms=round(elapsed_ms, 3),
        fast_path_cols=fast_cols,
        total_cols=k,
        min_value=float(np.min(Y_tilde)),
        max_coherence_error=coh_err,
        iterations_max=0,
        objective_mean=float(np.mean(obj_vals)) if obj_vals else 0.0,
        kkt_residual_max=kkt_max,
    )
    return out, stats


def _estimate_lipschitz_power_iter(
    apply_Q: Any,
    n_b: int,
    n_iters: int = 25,
    seed: int = 42,
) -> float:
    """Estimate largest eigenvalue of Q = S^T W^{-1} S via power iteration."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n_b, 1))
    v /= max(float(np.linalg.norm(v)), 1.0e-12)
    lam = 1.0
    for _ in range(n_iters):
        qv = apply_Q(v)
        nrm = float(np.linalg.norm(qv))
        if nrm <= 1.0e-18:
            return 1.0
        v = qv / nrm
        lam = float(np.sum(v * apply_Q(v)))
    # Safety margin prevents step overshoot
    return max(lam * 1.05, 1.0e-12)


def reconcile_nonneg_fista(
    Y_hat: np.ndarray,
    S: sp.spmatrix | np.ndarray,
    W: np.ndarray,
    bottom_indices: np.ndarray | None = None,
    agg_indices: np.ndarray | None = None,
    L_factor: np.ndarray | None = None,
    W_inv_op: Any | None = None,
    max_iter: int = 500,
    tol: float = 1.0e-6,
    ridge_eps: float = 1.0e-6,
    fast_path: bool = True,
    lipschitz_const: float | None = None,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, NonNegSolveStats]:
    """Scalable non-negative MinT via diagonally preconditioned FISTA with adaptive restart.

    Minimizes 0.5 (S b - y_hat)^T W^{-1} (S b - y_hat) subject to b >= 0 using
    exact Woodbury low-rank+diagonal solves (when ``W_inv_op`` is provided) or Cholesky
    triangular solves (zero explicit matrix inverses). Applies positive diagonal Jacobi
    preconditioning ``b = P u`` (preserving ``b >= 0``) so ill-conditioned hierarchies
    (cond(W) > 1e10) converge cleanly in tens of iterations.
    """
    t0 = time.perf_counter()
    Y2, was_1d = _as_2d_forecast(Y_hat)
    S_csc = _to_sparse_csc(S)
    b_idx, a_idx = _infer_bottom_and_agg(S_csc, bottom_indices, agg_indices)
    n_b = S_csc.shape[1]
    k = Y2.shape[1]

    b_tilde = np.empty((n_b, k), dtype=np.float64)
    Y_unc = reconcile_mint_dual_ju(
        Y2, S_csc, W, b_idx, a_idx, ridge_eps=ridge_eps, allow_ridge_fallback=True
    )
    b_unc = Y_unc[b_idx, :]

    if fast_path:
        ok_mask = np.min(b_unc, axis=0) >= -1.0e-12
        fast_cols = int(np.sum(ok_mask))
        if np.any(ok_mask):
            b_tilde[:, ok_mask] = np.maximum(0.0, b_unc[:, ok_mask])
        active_cols = np.where(~ok_mask)[0]
    else:
        fast_cols = 0
        active_cols = np.arange(k, dtype=np.int64)

    iters_used = 0
    obj_mean: float | None = 0.0
    kkt_max: float | None = 0.0

    if active_cols.size > 0:
        if W_inv_op is not None:
            def _apply_W_inv(vec: np.ndarray) -> np.ndarray:
                solved: np.ndarray = W_inv_op.apply(vec)
                return solved

            q_diag = np.asarray(W_inv_op.diag_St_Winv_S(S_csc), dtype=np.float64)
        else:
            if L_factor is None:
                L, _ = _cholesky_with_diagnostics(W, ridge_eps=ridge_eps, allow_ridge_fallback=True)
            else:
                L = np.asarray(L_factor, dtype=np.float64)
            c_pair = (L, True)

            def _apply_W_inv(vec: np.ndarray) -> np.ndarray:
                solved: np.ndarray = scipy.linalg.cho_solve(c_pair, vec, check_finite=False)
                return solved

            if S_csc.shape[0] <= 1000:
                A_tmp = scipy.linalg.solve_triangular(L, S_csc.toarray(), lower=True, check_finite=False)
                q_diag = np.maximum(np.sum(A_tmp * A_tmp, axis=0), 1.0e-18)
            else:
                inv_diag_w = 1.0 / np.maximum(np.diag(W), ridge_eps)
                q_diag = np.maximum(
                    np.asarray(S_csc.multiply(S_csc).T @ inv_diag_w, dtype=np.float64).ravel(),
                    1.0e-18,
                )

        # Positive diagonal Jacobi preconditioner P = diag(1 / sqrt(diag(Q)))
        p_scale = 1.0 / np.sqrt(q_diag)
        inv_p_scale = np.sqrt(q_diag)

        def _apply_Q_precond(u_mat: np.ndarray) -> np.ndarray:
            b_phys = p_scale[:, None] * u_mat
            q_b = np.asarray(S_csc.T @ _apply_W_inv(S_csc @ b_phys), dtype=np.float64)
            return np.asarray(p_scale[:, None] * q_b, dtype=np.float64)

        lip = (
            float(lipschitz_const)
            if lipschitz_const is not None and lipschitz_const > 0.0
            else _estimate_lipschitz_power_iter(_apply_Q_precond, n_b)
        )
        step = 1.0 / lip

        Y_act = Y2[:, active_cols]
        b_rhs_phys = np.asarray(S_csc.T @ _apply_W_inv(Y_act), dtype=np.float64)
        u_rhs = p_scale[:, None] * b_rhs_phys

        # Warm start in preconditioned coordinates u = P^{-1} b >= 0
        u = inv_p_scale[:, None] * np.maximum(0.0, b_unc[:, active_cols])
        z = u.copy()
        t_param = 1.0

        init_grad = _apply_Q_precond(u) - u_rhs
        init_scale = max(1.0, float(np.max(np.abs(init_grad))))

        for it in range(1, max_iter + 1):
            iters_used = it
            grad_z = _apply_Q_precond(z) - u_rhs
            u_next = np.maximum(0.0, z - step * grad_z)

            diff_u = u_next - u
            # Adaptive gradient restart (O'Donoghue & Candès 2015)
            if float(np.sum((z - u_next) * diff_u)) > 0.0:
                t_param = 1.0
                z = u_next.copy()
            else:
                t_next = 0.5 * (1.0 + float(np.sqrt(1.0 + 4.0 * t_param * t_param)))
                beta = (t_param - 1.0) / t_next
                z = u_next + beta * diff_u
                t_param = t_next

            u = u_next
            if it % 10 == 0 or it == max_iter:
                g_u = _apply_Q_precond(u) - u_rhs
                pg_resid = float(np.max(np.abs(u - np.maximum(0.0, u - step * g_u)))) / step
                if pg_resid <= tol * init_scale:
                    break

        x = np.maximum(0.0, p_scale[:, None] * u)
        if not np.all(np.isfinite(x)):
            raise NumericalInstabilityError("FISTA produced non-finite bottom-level forecasts.")

        b_tilde[:, active_cols] = x

        if return_stats:
            resid = np.asarray(S_csc @ x, dtype=np.float64) - Y_act
            w_inv_resid = _apply_W_inv(resid)
            obj_cols = 0.5 * np.sum(resid * w_inv_resid, axis=0)
            obj_mean = float(np.mean(obj_cols))
            grad_f = np.asarray(S_csc.T @ w_inv_resid, dtype=np.float64)
            primal_v = float(max(0.0, -np.min(x)))
            dual_v = float(max(0.0, -np.min(grad_f))) / max(1.0, float(np.max(np.abs(grad_f))))
            comp_v = float(np.max(np.abs(x * grad_f))) / max(1.0, float(np.max(np.abs(grad_f))))
            kkt_max = max(primal_v, dual_v, comp_v)

    Y_tilde = np.asarray(S_csc @ b_tilde, dtype=np.float64)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out = Y_tilde[:, 0] if was_1d else Y_tilde
    if not return_stats:
        return out

    coh_err = float(np.max(np.abs(Y_tilde - S_csc @ Y_tilde[b_idx, :])))
    stats = NonNegSolveStats(
        solver="fista_restart",
        elapsed_ms=round(elapsed_ms, 3),
        fast_path_cols=fast_cols,
        total_cols=k,
        min_value=float(np.min(Y_tilde)),
        max_coherence_error=coh_err,
        iterations_max=iters_used,
        objective_mean=obj_mean,
        kkt_residual_max=kkt_max,
    )
    return out, stats


def reconcile_nonneg_batch_dual_fista(
    Y_hat: np.ndarray,
    S: sp.spmatrix | np.ndarray,
    W: np.ndarray,
    bottom_indices: np.ndarray,
    agg_indices: np.ndarray,
    W_inv_op: Any | None = None,
    max_iter: int = 300,
    tol: float = 1.0e-5,
    ridge_eps: float = 1.0e-6,
) -> np.ndarray:
    """Memory-efficient FISTA for large hierarchies using Woodbury or Cholesky once.

    Wait-free batched wrapper designed for reconciling hundreds of bootstrap sample paths.
    """
    S_csc = _to_sparse_csc(S)
    L: np.ndarray | None = None
    if W_inv_op is not None:
        q_diag = np.asarray(W_inv_op.diag_St_Winv_S(S_csc), dtype=np.float64)
        p_scale = 1.0 / np.sqrt(q_diag)

        def _apply_Q_precond(u_mat: np.ndarray) -> np.ndarray:
            b_phys = p_scale[:, None] * u_mat
            q_b = np.asarray(S_csc.T @ W_inv_op.apply(S_csc @ b_phys), dtype=np.float64)
            return np.asarray(p_scale[:, None] * q_b, dtype=np.float64)

        lip = _estimate_lipschitz_power_iter(_apply_Q_precond, S_csc.shape[1], n_iters=20)
    else:
        L, _ = _cholesky_with_diagnostics(W, ridge_eps=ridge_eps, allow_ridge_fallback=True)
        if S_csc.shape[0] <= 1000:
            A_tmp = scipy.linalg.solve_triangular(L, S_csc.toarray(), lower=True, check_finite=False)
            q_diag = np.maximum(np.sum(A_tmp * A_tmp, axis=0), 1.0e-18)
        else:
            inv_diag_w = 1.0 / np.maximum(np.diag(W), ridge_eps)
            q_diag = np.maximum(
                np.asarray(S_csc.multiply(S_csc).T @ inv_diag_w, dtype=np.float64).ravel(),
                1.0e-18,
            )
        p_scale = 1.0 / np.sqrt(q_diag)
        c_pair = (L, True)

        def _apply_Q_dense(u_mat: np.ndarray) -> np.ndarray:
            b_phys = p_scale[:, None] * u_mat
            q_b = np.asarray(
                S_csc.T @ scipy.linalg.cho_solve(c_pair, S_csc @ b_phys, check_finite=False),
                dtype=np.float64,
            )
            return np.asarray(p_scale[:, None] * q_b, dtype=np.float64)

        lip = _estimate_lipschitz_power_iter(_apply_Q_dense, S_csc.shape[1], n_iters=20)

    res = reconcile_nonneg_fista(
        Y_hat=Y_hat,
        S=S_csc,
        W=W,
        bottom_indices=bottom_indices,
        agg_indices=agg_indices,
        L_factor=L,
        W_inv_op=W_inv_op,
        max_iter=max_iter,
        tol=tol,
        ridge_eps=ridge_eps,
        fast_path=True,
        lipschitz_const=lip,
        return_stats=False,
    )
    assert isinstance(res, np.ndarray)
    return res
