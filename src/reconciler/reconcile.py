"""Phase 3: From-scratch hierarchical point reconciliation (Cholesky and Dual-JU MinT).

Hard technical constraint: NEVER call ``np.linalg.inv`` in production reconciliation code.
The sole explicit-inverse routine ``reconcile_mint_naive_inv_benchmark_only`` is strictly
guarded by ``max_m`` and reserved exclusively for Phase 4 profiling comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg
import scipy.sparse as sp

from reconciler.exceptions import CoherenceError, NumericalInstabilityError


def _as_2d_forecast(Y_hat: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(Y_hat, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise NumericalInstabilityError("Base forecast array Y_hat contains NaN or Inf.")
    if arr.ndim == 1:
        return arr[:, None], True
    if arr.ndim == 2:
        return arr, False
    raise ValueError(f"Expected 1D (m,) or 2D (m, k) forecast array, got shape {arr.shape}.")


def _to_sparse_csc(S: sp.spmatrix | np.ndarray) -> sp.csc_matrix:
    if sp.issparse(S):
        return sp.csc_matrix(S, dtype=np.float64)
    return sp.csc_matrix(np.asarray(S, dtype=np.float64))


def _check_residuals(residuals: np.ndarray) -> np.ndarray:
    E = np.asarray(residuals, dtype=np.float64)
    if E.ndim != 2:
        raise ValueError(f"Residuals must be 2D (m, T), got shape {E.shape}.")
    if E.shape[0] == 0 or E.shape[1] == 0:
        raise NumericalInstabilityError(f"Residuals must be non-empty, got shape {E.shape}.")
    if not np.all(np.isfinite(E)):
        raise NumericalInstabilityError("Residuals contain NaN or Inf values.")
    return E


def estimate_raw_covariance(residuals: np.ndarray, center: bool = False) -> np.ndarray:
    """Compute unshrunk sample covariance (1/T) E E^T for diagnostics & singularity proof."""
    E = _check_residuals(residuals)
    if center:
        E = E - np.mean(E, axis=1, keepdims=True)
    t = float(E.shape[1])
    return np.asarray((E @ E.T) / t, dtype=np.float64)


def estimate_schafer_strimmer_covariance(
    residuals: np.ndarray,
    ridge_eps: float = 1.0e-6,
    center: bool = False,
) -> tuple[np.ndarray, float, int]:
    """Exact analytical Schäfer-Strimmer (2005) diagonal-target covariance shrinkage.

    Matches Nixtla's ``hierarchicalforecast`` uncentered second-moment convention when
    ``center=False`` (default), shrinking off-diagonal correlations toward 0 using the
    optimal closed-form intensity ``lambda* in [0, 1]`` while preserving diagonal
    variances (clamping zero-variance rows to ``ridge_eps`` for guaranteed SPD).

    Returns ``(W_shrink, lambda_opt, zero_var_count)``.
    """
    E = _check_residuals(residuals)
    m, t = E.shape
    if center:
        E = E - np.mean(E, axis=1, keepdims=True)

    # Uncentered second moment diagonal variances: var_i = (1/T) sum_t e_{it}^2
    var = np.mean(E * E, axis=1)
    zero_var_mask = var <= 1.0e-18
    zero_var_count = int(np.sum(zero_var_mask))

    if m == 1:
        w0 = float(max(var[0], ridge_eps))
        return np.array([[w0]], dtype=np.float64), 0.0, zero_var_count

    if t <= 1:
        # With T <= 1 sample, correlation variance is undefined; full diagonal shrinkage.
        diag_safe = np.maximum(var, ridge_eps)
        return np.diag(diag_safe), 1.0, zero_var_count

    # Standardize rows with non-zero variance to compute empirical correlation matrix R
    stds = np.sqrt(np.maximum(var, 0.0))
    active = stds > 1.0e-12
    W_sample = (E @ E.T) / float(t)

    # Compute Schäfer-Strimmer correlation shrinkage intensity matching Nixtla:
    # sum_{i != j} Var(r_ij) / sum_{i != j} r_ij^2
    X = np.zeros_like(E, dtype=np.float64)
    X[active, :] = E[active, :] / stds[active, None]

    # Sample correlation matrix (uncentered if center=False)
    # Using exact factor t / (t - 1) for unbiased empirical correlation variance
    denom_r = float(t)
    R = (X @ X.T) / denom_r
    np.fill_diagonal(R, 1.0)

    # Compute X_s = X^2; Var(r_ij) = (t / (t - 1)^3) * sum_t (x_{it} x_{jt} - r_ij)^2
    # Expanding sum_t (x_{it} x_{jt} - r_ij)^2 = (X^2 @ (X^2)^T)_ij - t * r_ij^2
    X2 = X * X
    sum_x2_x2 = X2 @ X2.T
    var_r_mat = (float(t) / (float(t - 1) ** 3)) * np.maximum(0.0, sum_x2_x2 - float(t) * (R * R))
    np.fill_diagonal(var_r_mat, 0.0)

    off_diag_r2 = R * R
    np.fill_diagonal(off_diag_r2, 0.0)

    num = float(np.sum(var_r_mat))
    den = float(np.sum(off_diag_r2))
    lam = 1.0 if den <= 1.0e-30 else float(np.clip(num / den, 0.0, 1.0))

    # Diagonal target matrix: preserve variance on diagonal, shrink off-diagonals by (1 - lam)
    W_shrink = (1.0 - lam) * W_sample
    diag_vals = np.diag(W_sample).copy()
    diag_safe = np.maximum(diag_vals, ridge_eps)
    np.fill_diagonal(W_shrink, diag_safe)

    # Enforce exact symmetry to guard against floating-point asymmetry
    W_shrink = 0.5 * (W_shrink + W_shrink.T)
    return W_shrink, lam, zero_var_count


@dataclass(frozen=True)
class WoodburyPrecisionOperator:
    """Exact Sherman-Morrison-Woodbury W_shrink^{-1} operator without forming W^{-1}.

    Exploits W_shrink = diag(d) + U_E @ U_E^T where U_E = sqrt((1 - lam)/T) * E has shape
    (m, T) with T << m. Applying W_shrink^{-1} @ V requires only a tiny (T x T) Cholesky
    solve and O(m * T * k) flops instead of O(m^2 * k).
    """

    inv_d: np.ndarray  # (m,)
    U_E: np.ndarray  # (m, T)
    L_K: np.ndarray  # (T, T) lower Cholesky of I_T + U_E^T D^{-1} U_E

    def apply(self, V: np.ndarray) -> np.ndarray:
        """Compute exact W_shrink^{-1} @ V for 1D (m,) or 2D (m, k) array V."""
        arr = np.asarray(V, dtype=np.float64)
        was_1d = arr.ndim == 1
        V2 = arr[:, None] if was_1d else arr
        dv = self.inv_d[:, None] * V2
        tmp = self.U_E.T @ dv
        sol = scipy.linalg.cho_solve((self.L_K, True), tmp, check_finite=False)
        out: np.ndarray = dv - self.inv_d[:, None] * (self.U_E @ sol)
        return out[:, 0] if was_1d else out

    def diag_St_Winv_S(self, S_csc: sp.csc_matrix) -> np.ndarray:
        """Compute exact diag(S^T W_shrink^{-1} S) in O(nnz(S) + m*T + n_b*T^2)."""
        S_sq = S_csc.multiply(S_csc)
        diag_d_term = np.asarray(S_sq.T @ self.inv_d, dtype=np.float64).ravel()
        scaled_U = self.inv_d[:, None] * self.U_E  # (m, T)
        Ut_Dinv_S = np.asarray((S_csc.T @ scaled_U).T, dtype=np.float64)  # (T, n_b)
        F = scipy.linalg.solve_triangular(self.L_K, Ut_Dinv_S, lower=True, check_finite=False)
        diag_lr = np.sum(F * F, axis=0)
        return np.asarray(np.maximum(diag_d_term - diag_lr, 1.0e-18), dtype=np.float64)


def build_woodbury_precision_operator(
    residuals: np.ndarray,
    lam: float,
    ridge_eps: float = 1.0e-6,
    center: bool = False,
) -> WoodburyPrecisionOperator | None:
    """Build exact Woodbury W_shrink^{-1} operator when shrinkage diagonal d > 0."""
    E = _check_residuals(residuals)
    if center:
        E = E - np.mean(E, axis=1, keepdims=True)
    _, t = E.shape
    if t == 0 or lam <= 1.0e-9:
        return None
    diag_sample = np.mean(E * E, axis=1)
    diag_safe = np.maximum(diag_sample, ridge_eps)
    d = diag_safe - (1.0 - lam) * diag_sample
    if np.any(d <= 1.0e-18):
        return None
    inv_d = 1.0 / d
    U_E = np.sqrt((1.0 - lam) / float(t)) * E
    K = np.eye(t, dtype=np.float64) + U_E.T @ (inv_d[:, None] * U_E)
    K = 0.5 * (K + K.T)
    L_K, _ = _cholesky_with_diagnostics(K, ridge_eps=1.0e-12, allow_ridge_fallback=True)
    return WoodburyPrecisionOperator(inv_d=inv_d, U_E=U_E, L_K=L_K)


def _build_U_transpose(
    S_csc: sp.csc_matrix,
    bottom_indices: np.ndarray,
    agg_indices: np.ndarray,
) -> sp.csc_matrix:
    """Build sparse null-space constraint matrix U^T such that U^T @ S == 0.

    Permuted layout: row order is [agg_indices; bottom_indices], where S_agg = C and
    S_bottom = I_{n_b}. Then U^T has shape (n_agg, m) with columns at agg_indices equal
    to I_{n_agg} and columns at bottom_indices equal to -C.
    """
    m, n_b = S_csc.shape
    n_a = int(agg_indices.size)
    C = S_csc[agg_indices, :].tocoo()

    rows = np.concatenate([np.arange(n_a, dtype=np.int64), C.row.astype(np.int64)])
    cols = np.concatenate([agg_indices.astype(np.int64), bottom_indices[C.col].astype(np.int64)])
    data = np.concatenate(
        [np.ones(n_a, dtype=np.float64), -C.data.astype(np.float64)]
    )
    return sp.csc_matrix((data, (rows, cols)), shape=(n_a, m))


def _cholesky_with_diagnostics(
    W: np.ndarray,
    ridge_eps: float = 0.0,
    allow_ridge_fallback: bool = False,
) -> tuple[np.ndarray, bool]:
    """Compute lower Cholesky factor L such that W = L L^T."""
    sym = 0.5 * (np.asarray(W, dtype=np.float64) + np.asarray(W, dtype=np.float64).T)
    if not np.all(np.isfinite(sym)):
        raise NumericalInstabilityError("Covariance matrix W contains NaN or Inf values.")

    try:
        L, _ = scipy.linalg.cho_factor(sym, lower=True, check_finite=False)
        return np.tril(L), True
    except scipy.linalg.LinAlgError as exc:
        if not allow_ridge_fallback or ridge_eps <= 0.0:
            raise NumericalInstabilityError(
                f"Covariance matrix W is not positive definite (Cholesky failed): {exc}"
            ) from exc

    m = sym.shape[0]
    scale = float(np.mean(np.diag(sym)))
    base_eps = max(ridge_eps, scale * 1.0e-10)
    for mult in (1.0, 10.0, 100.0, 1.0e4, 1.0e6):
        jitter = base_eps * mult
        try:
            W_jit = sym.copy()
            W_jit[np.diag_indices(m)] += jitter
            L, _ = scipy.linalg.cho_factor(W_jit, lower=True, check_finite=False)
            return np.tril(L), True
        except scipy.linalg.LinAlgError:
            continue
    raise NumericalInstabilityError(
        "Covariance matrix W remained non-SPD even after adaptive ridge fallback."
    )


def reconcile_bottom_up(
    Y_hat: np.ndarray,
    S: sp.spmatrix | np.ndarray,
    bottom_indices: np.ndarray,
) -> np.ndarray:
    """Bottom-Up reconciliation: Y_tilde = S @ Y_hat[bottom_indices]."""
    Y2, was_1d = _as_2d_forecast(Y_hat)
    S_csc = _to_sparse_csc(S)
    b_hat = Y2[np.asarray(bottom_indices, dtype=np.int64), :]
    Y_tilde = np.asarray(S_csc @ b_hat, dtype=np.float64)
    out_naive: np.ndarray = Y_tilde[:, 0] if was_1d else Y_tilde
    return out_naive

def reconcile_top_down(
    Y_hat: np.ndarray,
    S: sp.spmatrix | np.ndarray,
    Y_hist: np.ndarray,
    bottom_indices: np.ndarray,
    top_index: int = 0,
    method: str = "average_proportions",
) -> np.ndarray:
    """Top-Down reconciliation using historical average or proportion-of-averages."""
    Y2, was_1d = _as_2d_forecast(Y_hat)
    S_csc = _to_sparse_csc(S)
    b_idx = np.asarray(bottom_indices, dtype=np.int64)
    H = np.asarray(Y_hist, dtype=np.float64)
    if H.ndim != 2:
        raise ValueError(f"Y_hist must be 2D (m, T), got shape {H.shape}.")
    if not np.all(np.isfinite(H)):
        raise NumericalInstabilityError("Y_hist contains NaN or Inf values.")

    top_hist = H[top_index, :]
    bottom_hist = H[b_idx, :]

    if method == "average_proportions":
        nonzero = top_hist != 0.0
        if not np.any(nonzero):
            proportions = np.full(b_idx.size, 1.0 / float(b_idx.size), dtype=np.float64)
        else:
            proportions = np.mean(bottom_hist[:, nonzero] / top_hist[None, nonzero], axis=1)
    elif method == "proportion_averages":
        total_sum = float(np.sum(top_hist))
        if abs(total_sum) <= 1.0e-18:
            proportions = np.full(b_idx.size, 1.0 / float(b_idx.size), dtype=np.float64)
        else:
            proportions = np.sum(bottom_hist, axis=1) / total_sum
    elif method == "forecast_proportions":
        # Top-down forecast proportions along bottom vs top predicted sum
        top_fc = Y2[top_index, :]
        bot_fc = np.maximum(0.0, Y2[b_idx, :])
        bot_sum = np.sum(bot_fc, axis=0, keepdims=True)
        safe_denom = np.where(bot_sum > 1.0e-18, bot_sum, 1.0)
        b_tilde = np.where(
            bot_sum > 1.0e-18,
            (bot_fc / safe_denom) * top_fc[None, :],
            top_fc[None, :] / float(b_idx.size),
        )
        Y_tilde = np.asarray(S_csc @ b_tilde, dtype=np.float64)
        out_fp: np.ndarray = Y_tilde[:, 0] if was_1d else Y_tilde
        return out_fp
    else:
        raise ValueError(
            f"Unknown top-down method '{method}'. "
            "Use 'average_proportions', 'proportion_averages', or 'forecast_proportions'."
        )

    b_tilde = proportions[:, None] * Y2[top_index : top_index + 1, :]
    Y_tilde = np.asarray(S_csc @ b_tilde, dtype=np.float64)
    out_naive: np.ndarray = Y_tilde[:, 0] if was_1d else Y_tilde
    return out_naive

def reconcile_ols(
    Y_hat: np.ndarray,
    S: sp.spmatrix | np.ndarray,
) -> np.ndarray:
    """OLS reconciliation via Cholesky solve on (S^T S) b_tilde = S^T Y_hat."""
    Y2, was_1d = _as_2d_forecast(Y_hat)
    S_csc = _to_sparse_csc(S)
    gram = np.asarray((S_csc.T @ S_csc).toarray(), dtype=np.float64)
    gram = 0.5 * (gram + gram.T)
    rhs = np.asarray(S_csc.T @ Y2, dtype=np.float64)
    c, lower = scipy.linalg.cho_factor(gram, lower=True, check_finite=False)
    b_tilde = scipy.linalg.cho_solve((c, lower), rhs, check_finite=False)
    Y_tilde = np.asarray(S_csc @ b_tilde, dtype=np.float64)
    out_naive: np.ndarray = Y_tilde[:, 0] if was_1d else Y_tilde
    return out_naive

def reconcile_mint_wls(
    Y_hat: np.ndarray,
    S: sp.spmatrix | np.ndarray,
    residuals: np.ndarray | None = None,
    mode: str = "wls_struct",
    ridge_eps: float = 1.0e-6,
) -> np.ndarray:
    """MinT-WLS reconciliation using diagonal weights without forming dense W."""
    Y2, was_1d = _as_2d_forecast(Y_hat)
    S_csc = _to_sparse_csc(S)

    if mode == "wls_struct":
        diag_w = np.asarray(S_csc.sum(axis=1)).ravel()
    elif mode == "wls_var":
        if residuals is None:
            raise ValueError("residuals are required for mode='wls_var'.")
        E = _check_residuals(residuals)
        if E.shape[0] != S_csc.shape[0]:
            raise ValueError(
                f"residuals series count ({E.shape[0]}) != S rows ({S_csc.shape[0]})."
            )
        diag_w = np.mean(E * E, axis=1)
    else:
        raise ValueError(f"Unknown WLS mode '{mode}'. Use 'wls_struct' or 'wls_var'.")

    diag_w = np.maximum(diag_w, ridge_eps)
    inv_w = 1.0 / diag_w
    W_inv_S = sp.diags(inv_w, format="csc") @ S_csc
    gram = np.asarray((S_csc.T @ W_inv_S).toarray(), dtype=np.float64)
    gram = 0.5 * (gram + gram.T)
    rhs = np.asarray(S_csc.T @ (inv_w[:, None] * Y2), dtype=np.float64)
    c, lower = scipy.linalg.cho_factor(gram, lower=True, check_finite=False)
    b_tilde = scipy.linalg.cho_solve((c, lower), rhs, check_finite=False)
    Y_tilde = np.asarray(S_csc @ b_tilde, dtype=np.float64)
    out_naive: np.ndarray = Y_tilde[:, 0] if was_1d else Y_tilde
    return out_naive

def reconcile_mint_cholesky(
    Y_hat: np.ndarray,
    S: sp.spmatrix | np.ndarray,
    W: np.ndarray,
    ridge_eps: float = 0.0,
    allow_ridge_fallback: bool = False,
    return_factors: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Primal Cholesky MinT solve without ever inverting W explicitly.

    Steps:
        1. Factorize W = L L^T via Cholesky.
        2. Solve L A = S and L u = Y_hat via triangular solves.
        3. Factorize M = A^T A via Cholesky and solve M b_tilde = A^T u.
        4. Return Y_tilde = S b_tilde.
    """
    Y2, was_1d = _as_2d_forecast(Y_hat)
    S_csc = _to_sparse_csc(S)
    S_dense = S_csc.toarray()
    L, _ = _cholesky_with_diagnostics(W, ridge_eps=ridge_eps, allow_ridge_fallback=allow_ridge_fallback)

    A = scipy.linalg.solve_triangular(L, S_dense, lower=True, check_finite=False)
    u = scipy.linalg.solve_triangular(L, Y2, lower=True, check_finite=False)
    gram = A.T @ A
    gram = 0.5 * (gram + gram.T)
    rhs = A.T @ u
    c_m, lower_m = scipy.linalg.cho_factor(gram, lower=True, check_finite=False)
    b_tilde = scipy.linalg.cho_solve((c_m, lower_m), rhs, check_finite=False)
    Y_tilde = np.asarray(S_csc @ b_tilde, dtype=np.float64)
    out = Y_tilde[:, 0] if was_1d else Y_tilde
    if return_factors:
        return out, {"L": L, "A": A, "u": u, "b_tilde": b_tilde}
    return out


def reconcile_mint_dual_ju(
    Y_hat: np.ndarray,
    S: sp.spmatrix | np.ndarray,
    W: np.ndarray,
    bottom_indices: np.ndarray,
    agg_indices: np.ndarray,
    ridge_eps: float = 0.0,
    allow_ridge_fallback: bool = False,
) -> np.ndarray:
    """Dual (J, U) Cholesky MinT reformulation (Wickramasuriya et al. 2019, Prop. 1).

    Solves only an (n_agg x n_agg) SPD system G = U^T W U instead of factoring an
    m x m matrix:
        b_tilde = Y_hat_bottom - (W U)_bottom G^{-1} (U^T Y_hat)
        Y_tilde = S b_tilde
    """
    Y2, was_1d = _as_2d_forecast(Y_hat)
    S_csc = _to_sparse_csc(S)
    b_idx = np.asarray(bottom_indices, dtype=np.int64)
    a_idx = np.asarray(agg_indices, dtype=np.int64)

    if a_idx.size == 0:
        out_empty: np.ndarray = Y2[:, 0] if was_1d else Y2.copy()
        return out_empty

    W_arr = 0.5 * (np.asarray(W, dtype=np.float64) + np.asarray(W, dtype=np.float64).T)
    if not np.all(np.isfinite(W_arr)):
        raise NumericalInstabilityError("Covariance matrix W contains NaN or Inf values.")

    U_T = _build_U_transpose(S_csc, b_idx, a_idx)
    # W @ U = (U_T @ W)^T avoids materializing dense U
    U_T_W = U_T @ W_arr
    WU = U_T_W.T
    G = np.asarray(U_T @ WU, dtype=np.float64)
    G = 0.5 * (G + G.T)

    L_g, _ = _cholesky_with_diagnostics(G, ridge_eps=ridge_eps, allow_ridge_fallback=allow_ridge_fallback)
    rhs = np.asarray(U_T @ Y2, dtype=np.float64)
    alpha = scipy.linalg.cho_solve((L_g, True), rhs, check_finite=False)
    b_tilde = Y2[b_idx, :] - WU[b_idx, :] @ alpha
    Y_tilde = np.asarray(S_csc @ b_tilde, dtype=np.float64)
    out_naive: np.ndarray = Y_tilde[:, 0] if was_1d else Y_tilde
    return out_naive

def reconcile_mint_naive_inv_benchmark_only(
    Y_hat: np.ndarray,
    S: sp.spmatrix | np.ndarray,
    W: np.ndarray,
    max_m: int = 1500,
) -> np.ndarray:
    """Naive dense matrix-inverse MinT strictly for Phase 4 small-m profiling comparisons."""
    Y2, was_1d = _as_2d_forecast(Y_hat)
    W_arr = np.asarray(W, dtype=np.float64)
    m = int(W_arr.shape[0])
    if m > max_m:
        raise ValueError(
            f"Refusing naive dense inverse for m={m} > max_m={max_m}. "
            "Use Cholesky or Dual-JU MinT instead."
        )
    S_dense = _to_sparse_csc(S).toarray()
    W_inv = np.linalg.inv(W_arr)  # Strictly isolated benchmark-only baseline
    St_Winv = S_dense.T @ W_inv
    G_inv = np.linalg.inv(St_Winv @ S_dense)
    b_tilde = G_inv @ (St_Winv @ Y2)
    Y_tilde = S_dense @ b_tilde
    out_naive: np.ndarray = Y_tilde[:, 0] if was_1d else Y_tilde
    return out_naive

@dataclass
class FittedReconciler:
    """Pre-factored reconciler for fast repeated calls across horizons and bootstrap paths."""

    method: str
    S_csc: sp.csc_matrix
    bottom_indices: np.ndarray
    agg_indices: np.ndarray
    shrinkage_lambda: float | None = None
    zero_var_count: int = 0
    _W: np.ndarray | None = None
    _L_g: np.ndarray | None = None
    _WU_bottom: np.ndarray | None = None
    _U_T: sp.csc_matrix | None = None
    _inv_w: np.ndarray | None = None
    _gram_cho: tuple[np.ndarray, bool] | None = None
    _proportions: np.ndarray | None = None
    _top_index: int = 0
    _top_down_mode: str = "average_proportions"

    def reconcile(self, Y_hat: np.ndarray) -> np.ndarray:
        """Apply pre-factored linear reconciliation to 1D (m,) or 2D (m, k) base forecasts."""
        Y2, was_1d = _as_2d_forecast(Y_hat)
        if self.method == "bottom_up":
            Y_tilde = np.asarray(self.S_csc @ Y2[self.bottom_indices, :], dtype=np.float64)
        elif self.method == "top_down":
            if self._proportions is not None:
                b_tilde = self._proportions[:, None] * Y2[self._top_index : self._top_index + 1, :]
                Y_tilde = np.asarray(self.S_csc @ b_tilde, dtype=np.float64)
            else:
                top_fc = Y2[self._top_index, :]
                bot_fc = np.maximum(0.0, Y2[self.bottom_indices, :])
                bot_sum = np.sum(bot_fc, axis=0, keepdims=True)
                safe_denom = np.where(bot_sum > 1.0e-18, bot_sum, 1.0)
                b_tilde = np.where(
                    bot_sum > 1.0e-18,
                    (bot_fc / safe_denom) * top_fc[None, :],
                    top_fc[None, :] / float(self.bottom_indices.size),
                )
                Y_tilde = np.asarray(self.S_csc @ b_tilde, dtype=np.float64)
        elif self.method in {"ols", "mint_wls_struct", "mint_wls_var"}:
            assert self._inv_w is not None and self._gram_cho is not None
            rhs = np.asarray(self.S_csc.T @ (self._inv_w[:, None] * Y2), dtype=np.float64)
            b_tilde = scipy.linalg.cho_solve(self._gram_cho, rhs, check_finite=False)
            Y_tilde = np.asarray(self.S_csc @ b_tilde, dtype=np.float64)
        elif self.method == "mint_shrink":
            if self.agg_indices.size == 0:
                Y_tilde = Y2.copy()
            else:
                assert (
                    self._L_g is not None
                    and self._WU_bottom is not None
                    and self._U_T is not None
                )
                rhs = np.asarray(self._U_T @ Y2, dtype=np.float64)
                alpha = scipy.linalg.cho_solve((self._L_g, True), rhs, check_finite=False)
                b_tilde = Y2[self.bottom_indices, :] - self._WU_bottom @ alpha
                Y_tilde = np.asarray(self.S_csc @ b_tilde, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported reconciliation method '{self.method}'.")
        out_rec: np.ndarray = Y_tilde[:, 0] if was_1d else Y_tilde
        return out_rec
    @property
    def covariance(self) -> np.ndarray | None:
        return self._W

    def check_projection_idempotence(self, rng: np.random.Generator | None = None) -> float:
        """Verify S P S == S on a random bottom-level vector probe."""
        gen = rng if rng is not None else np.random.default_rng(42)
        b = gen.normal(10.0, 3.0, size=(self.S_csc.shape[1], 3))
        y_coh = np.asarray(self.S_csc @ b, dtype=np.float64)
        y_rec = self.reconcile(y_coh)
        err = float(np.max(np.abs(y_rec - y_coh)))
        if err > 1.0e-6:
            raise CoherenceError(f"Projection property violated: ||S P S b - S b||_inf = {err:.3e}")
        return err


def fit_reconciler(
    method: str,
    S: sp.spmatrix | np.ndarray,
    bottom_indices: np.ndarray,
    agg_indices: np.ndarray | None = None,
    residuals: np.ndarray | None = None,
    Y_hist: np.ndarray | None = None,
    top_index: int = 0,
    top_down_mode: str = "average_proportions",
    ridge_eps: float = 1.0e-6,
    keep_W: bool = True,
) -> FittedReconciler:
    """Fit and pre-factorize a hierarchical reconciler."""
    S_csc = _to_sparse_csc(S)
    b_idx = np.asarray(bottom_indices, dtype=np.int64)
    if agg_indices is None:
        b_set = set(b_idx.tolist())
        a_idx = np.asarray([i for i in range(S_csc.shape[0]) if i not in b_set], dtype=np.int64)
    else:
        a_idx = np.asarray(agg_indices, dtype=np.int64)

    norm_method = "mint_wls_struct" if method == "mint_wls" else method

    if norm_method == "bottom_up":
        return FittedReconciler(method=norm_method, S_csc=S_csc, bottom_indices=b_idx, agg_indices=a_idx)

    if norm_method == "top_down":
        props: np.ndarray | None = None
        if top_down_mode != "forecast_proportions":
            if Y_hist is None:
                raise ValueError("Y_hist is required for historical Top-Down reconciliation.")
            H = np.asarray(Y_hist, dtype=np.float64)
            top_hist = H[top_index, :]
            bot_hist = H[b_idx, :]
            if top_down_mode == "average_proportions":
                nz = top_hist != 0.0
                props = (
                    np.mean(bot_hist[:, nz] / top_hist[None, nz], axis=1)
                    if np.any(nz)
                    else np.full(b_idx.size, 1.0 / float(b_idx.size))
                )
            elif top_down_mode == "proportion_averages":
                s_top = float(np.sum(top_hist))
                props = (
                    np.sum(bot_hist, axis=1) / s_top
                    if abs(s_top) > 1.0e-18
                    else np.full(b_idx.size, 1.0 / float(b_idx.size))
                )
            else:
                raise ValueError(f"Unknown top_down_mode '{top_down_mode}'.")
        return FittedReconciler(
            method=norm_method,
            S_csc=S_csc,
            bottom_indices=b_idx,
            agg_indices=a_idx,
            _proportions=props,
            _top_index=top_index,
            _top_down_mode=top_down_mode,
        )

    if norm_method in {"ols", "mint_wls_struct", "mint_wls_var"}:
        if norm_method == "ols":
            inv_w = np.ones(S_csc.shape[0], dtype=np.float64)
        elif norm_method == "mint_wls_struct":
            inv_w = 1.0 / np.maximum(np.asarray(S_csc.sum(axis=1)).ravel(), ridge_eps)
        else:
            if residuals is None:
                raise ValueError("residuals required for mint_wls_var.")
            E = _check_residuals(residuals)
            inv_w = 1.0 / np.maximum(np.mean(E * E, axis=1), ridge_eps)
        W_inv_S = sp.diags(inv_w, format="csc") @ S_csc
        gram = np.asarray((S_csc.T @ W_inv_S).toarray(), dtype=np.float64)
        gram = 0.5 * (gram + gram.T)
        c_m, lower_m = scipy.linalg.cho_factor(gram, lower=True, check_finite=False)
        return FittedReconciler(
            method=norm_method,
            S_csc=S_csc,
            bottom_indices=b_idx,
            agg_indices=a_idx,
            _inv_w=inv_w,
            _gram_cho=(c_m, lower_m),
        )

    if norm_method == "mint_shrink":
        if residuals is None:
            raise ValueError("residuals required for mint_shrink.")
        W_shrink, lam, zero_var_count = estimate_schafer_strimmer_covariance(
            residuals, ridge_eps=ridge_eps
        )
        if a_idx.size == 0:
            return FittedReconciler(
                method=norm_method,
                S_csc=S_csc,
                bottom_indices=b_idx,
                agg_indices=a_idx,
                shrinkage_lambda=lam,
                zero_var_count=zero_var_count,
                _W=W_shrink if keep_W else None,
            )
        U_T = _build_U_transpose(S_csc, b_idx, a_idx)
        U_T_W = U_T @ W_shrink
        WU = U_T_W.T
        G = np.asarray(U_T @ WU, dtype=np.float64)
        G = 0.5 * (G + G.T)
        L_g, _ = _cholesky_with_diagnostics(G, ridge_eps=ridge_eps, allow_ridge_fallback=True)
        return FittedReconciler(
            method=norm_method,
            S_csc=S_csc,
            bottom_indices=b_idx,
            agg_indices=a_idx,
            shrinkage_lambda=lam,
            zero_var_count=zero_var_count,
            _W=W_shrink if keep_W else None,
            _L_g=L_g,
            _WU_bottom=np.asarray(WU[b_idx, :], dtype=np.float64),
            _U_T=U_T,
        )

    raise ValueError(f"Unsupported reconciliation method '{method}'.")
