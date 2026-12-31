"""Phase 5: Coherent probabilistic reconciliation via OOS residual bootstrap sample paths."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg
import scipy.sparse as sp

from reconciler.hierarchy import assert_no_temporal_leakage
from reconciler.metrics import quantile_crossing_rate
from reconciler.nonneg import reconcile_nonneg_fista
from reconciler.profiler import profile_block
from reconciler.reconcile import (
    WoodburyPrecisionOperator,
    _cholesky_with_diagnostics,
    _to_sparse_csc,
    build_woodbury_precision_operator,
    fit_reconciler,
)


@dataclass
class ProbabilisticResult:
    """Result container for coherent probabilistic sample-path reconciliation."""

    method: str
    sampler: str
    quantiles: dict[float, np.ndarray]  # q -> (n_windows, m, h)
    point_mean: np.ndarray  # (n_windows, m, h)
    sample_coherence_max_error: float
    negative_sample_count: int
    negative_sample_pct: float
    quantile_crossing_count: int
    quantile_crossing_rate: float
    runtime_ms: float
    peak_ram_mb: float
    last_window_samples: np.ndarray | None = None  # optional (B, m, h) for plotting/CRPS
    window_crps: list[float] | None = None
    notes: str = ""


def sample_joint_oos_residuals(
    oos_residuals: np.ndarray,
    n_samples: int,
    horizon: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample joint cross-series residual paths from strictly out-of-sample residuals.

    Accepts ``oos_residuals`` of shape ``(m, T_cal)`` or ``(n_cal_windows, m, h)``.
    Returns shape ``(n_samples, m, horizon)`` preserving exact cross-series dependence
    and non-Gaussian intermittent skewness.
    """
    E = np.asarray(oos_residuals, dtype=np.float64)
    if E.ndim == 3:
        n_cw, m, h_cal = E.shape
        if h_cal == horizon:
            # Horizon-matched joint draw across calibration windows
            win_idx = rng.integers(0, n_cw, size=(n_samples, horizon))
            out = np.empty((n_samples, m, horizon), dtype=np.float64)
            for h_step in range(horizon):
                out[:, :, h_step] = E[win_idx[:, h_step], :, h_step]
            return out
        E = np.transpose(E, (1, 0, 2)).reshape(m, n_cw * h_cal)

    if E.ndim != 2:
        raise ValueError(f"Expected 2D or 3D oos_residuals, got shape {E.shape}.")
    m, t_cal = E.shape
    if t_cal == 0:
        raise ValueError("oos_residuals must contain at least one calibration period.")

    time_idx = rng.integers(0, t_cal, size=(n_samples, horizon))
    # Transpose to (n_samples, m, horizon)
    sampled = E[:, time_idx]
    return np.transpose(sampled, (1, 0, 2)).astype(np.float64, copy=False)


def sample_gaussian_residuals(
    W: np.ndarray,
    n_samples: int,
    horizon: int,
    rng: np.random.Generator,
    ridge_eps: float = 1.0e-6,
    L_factor: np.ndarray | None = None,
) -> np.ndarray:
    """Sample multivariate Gaussian residual paths e = L z via Cholesky factorization.

    Included to honestly measure negative-mass smearing on intermittent zero-heavy SKUs
    compared against joint empirical OOS residual bootstrap.
    """
    if L_factor is None:
        L, _ = _cholesky_with_diagnostics(W, ridge_eps=ridge_eps, allow_ridge_fallback=True)
    else:
        L = np.asarray(L_factor, dtype=np.float64)
    m = L.shape[0]
    z = rng.standard_normal((m, n_samples * horizon))
    e = L @ z
    return np.transpose(e.reshape(m, n_samples, horizon), (1, 0, 2))


def reconcile_probabilistic_paths(
    point_forecasts: np.ndarray,
    oos_residuals: np.ndarray,
    S: sp.spmatrix | np.ndarray,
    bottom_indices: np.ndarray,
    agg_indices: np.ndarray,
    method: str = "mint_shrink_nonneg",
    sampler: str = "empirical",
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.80, 0.8181818181818182, 0.90),
    n_samples: int = 500,
    seed: int = 42,
    ridge_eps: float = 1.0e-6,
    residual_dates: np.ndarray | None = None,
    eval_dates: np.ndarray | None = None,
    actuals_for_crps: np.ndarray | None = None,
    keep_last_window_samples: bool = False,
    fista_max_iter: int = 200,
    fista_tol: float = 1.0e-5,
) -> ProbabilisticResult:
    """Generate and reconcile joint probabilistic sample paths window by window.

    Streams per window to keep peak RSS low on M5 (e.g. m=6,131, B=500, h=7).
    """
    from reconciler._native import crps_empirical_fast

    if residual_dates is not None and eval_dates is not None:
        # Enforce strict residual-vs-eval temporal separation
        assert_no_temporal_leakage(
            np.array([np.min(residual_dates) - np.timedelta64(1, "D")]),
            residual_dates,
            residual_dates=residual_dates,
            eval_dates=eval_dates,
        )

    pf = np.asarray(point_forecasts, dtype=np.float64)
    if pf.ndim != 3:
        raise ValueError(f"Expected 3D point_forecasts (n_windows, m, h), got shape {pf.shape}.")
    n_w, m, h = pf.shape
    S_csc = _to_sparse_csc(S)
    b_idx = np.asarray(bottom_indices, dtype=np.int64)
    a_idx = np.asarray(agg_indices, dtype=np.int64)

    E_raw = np.asarray(oos_residuals, dtype=np.float64)
    E_2d = (
        np.transpose(E_raw, (1, 0, 2)).reshape(m, -1) if E_raw.ndim == 3 else E_raw
    )

    rng = np.random.default_rng(seed)
    qs_sorted = tuple(sorted(float(q) for q in quantiles))
    q_arrays: dict[float, np.ndarray] = {
        q: np.empty((n_w, m, h), dtype=np.float64) for q in qs_sorted
    }
    point_mean = np.empty((n_w, m, h), dtype=np.float64)

    max_coh_err = 0.0
    neg_count = 0
    total_vals = 0
    last_samples: np.ndarray | None = None
    win_crps: list[float] | None = [] if actuals_for_crps is not None else None

    with profile_block(f"prob_{method}_{sampler}") as prof:
        rec = None
        L_W: np.ndarray | None = None
        woodbury_op: WoodburyPrecisionOperator | None = None
        lip_cached: float | None = None

        if method in {"mint_shrink", "mint_shrink_nonneg"}:
            rec = fit_reconciler(
                method="mint_shrink",
                S=S_csc,
                bottom_indices=b_idx,
                agg_indices=a_idx,
                residuals=E_2d,
                ridge_eps=ridge_eps,
                keep_W=True,
            )
            assert rec.covariance is not None
            if method == "mint_shrink_nonneg" and rec.shrinkage_lambda is not None:
                woodbury_op = build_woodbury_precision_operator(
                    E_2d, lam=rec.shrinkage_lambda, ridge_eps=ridge_eps
                )
            if sampler == "gaussian" or (method == "mint_shrink_nonneg" and woodbury_op is None):
                L_W, _ = _cholesky_with_diagnostics(
                    rec.covariance, ridge_eps=ridge_eps, allow_ridge_fallback=True
                )
            if method == "mint_shrink_nonneg":
                from reconciler.nonneg import _estimate_lipschitz_power_iter

                if woodbury_op is not None:
                    w_op = woodbury_op
                    p_sc = 1.0 / np.sqrt(w_op.diag_St_Winv_S(S_csc))

                    def _apply_Q_precond(u_mat: np.ndarray) -> np.ndarray:
                        b_phys = p_sc[:, None] * u_mat
                        return np.asarray(
                            p_sc[:, None] * (S_csc.T @ w_op.apply(S_csc @ b_phys)),
                            dtype=np.float64,
                        )

                    lip_cached = _estimate_lipschitz_power_iter(
                        _apply_Q_precond, S_csc.shape[1], n_iters=20
                    )
                elif L_W is not None:
                    c_pair = (L_W, True)
                    if S_csc.shape[0] <= 1000:
                        A_tmp = scipy.linalg.solve_triangular(
                            L_W, S_csc.toarray(), lower=True, check_finite=False
                        )
                        q_d = np.maximum(np.sum(A_tmp * A_tmp, axis=0), 1.0e-18)
                    else:
                        inv_dw = 1.0 / np.maximum(np.diag(rec.covariance), ridge_eps)
                        q_d = np.maximum(
                            np.asarray(S_csc.multiply(S_csc).T @ inv_dw, dtype=np.float64).ravel(),
                            1.0e-18,
                        )
                    p_sc_d = 1.0 / np.sqrt(q_d)

                    def _apply_Q_dense(u_mat: np.ndarray) -> np.ndarray:
                        b_phys = p_sc_d[:, None] * u_mat
                        return np.asarray(
                            p_sc_d[:, None]
                            * (
                                S_csc.T
                                @ scipy.linalg.cho_solve(
                                    c_pair, S_csc @ b_phys, check_finite=False
                                )
                            ),
                            dtype=np.float64,
                        )

                    lip_cached = _estimate_lipschitz_power_iter(
                        _apply_Q_dense, S_csc.shape[1], n_iters=20
                    )
        elif method in {"bottom_up", "bottom_up_nonneg", "unreconciled"}:
            if sampler == "gaussian":
                rec = fit_reconciler(
                    method="mint_shrink",
                    S=S_csc,
                    bottom_indices=b_idx,
                    agg_indices=a_idx,
                    residuals=E_2d,
                    ridge_eps=ridge_eps,
                    keep_W=True,
                )
                assert rec.covariance is not None
                L_W, _ = _cholesky_with_diagnostics(
                    rec.covariance, ridge_eps=ridge_eps, allow_ridge_fallback=True
                )
        else:
            raise ValueError(
                f"Unknown probabilistic method '{method}'. "
                "Use 'unreconciled', 'bottom_up', 'bottom_up_nonneg', "
                "'mint_shrink', or 'mint_shrink_nonneg'."
            )

        for w_idx in range(n_w):
            if sampler == "empirical":
                eps = sample_joint_oos_residuals(E_raw, n_samples=n_samples, horizon=h, rng=rng)
            elif sampler == "gaussian":
                assert rec is not None and rec.covariance is not None
                eps = sample_gaussian_residuals(
                    rec.covariance,
                    n_samples=n_samples,
                    horizon=h,
                    rng=rng,
                    ridge_eps=ridge_eps,
                    L_factor=L_W,
                )
            else:
                raise ValueError(f"Unknown sampler '{sampler}'. Use 'empirical' or 'gaussian'.")

            # Un-reconciled predictive sample paths: (B, m, h)
            raw_paths = pf[w_idx : w_idx + 1, :, :] + eps
            # Flatten to (m, B * h) for batched linear/QP reconciliation
            raw_mat = np.transpose(raw_paths, (1, 0, 2)).reshape(m, n_samples * h)

            if method == "unreconciled":
                rec_mat = raw_mat
            elif method == "bottom_up":
                rec_mat = np.asarray(S_csc @ raw_mat[b_idx, :], dtype=np.float64)
            elif method == "bottom_up_nonneg":
                b_pos = np.maximum(0.0, raw_mat[b_idx, :])
                rec_mat = np.asarray(S_csc @ b_pos, dtype=np.float64)
            elif method == "mint_shrink":
                assert rec is not None
                rec_mat = rec.reconcile(raw_mat)
            elif method == "mint_shrink_nonneg":
                assert rec is not None and rec.covariance is not None
                rec_res = reconcile_nonneg_fista(
                    Y_hat=raw_mat,
                    S=S_csc,
                    W=rec.covariance,
                    bottom_indices=b_idx,
                    agg_indices=a_idx,
                    L_factor=L_W,
                    W_inv_op=woodbury_op,
                    max_iter=fista_max_iter,
                    tol=fista_tol,
                    ridge_eps=ridge_eps,
                    fast_path=True,
                    lipschitz_const=lip_cached,
                    return_stats=False,
                )
                assert isinstance(rec_res, np.ndarray)
                rec_mat = rec_res
            else:
                raise ValueError(f"Unsupported method '{method}'.")

            rec_paths = np.transpose(rec_mat.reshape(m, n_samples, h), (1, 0, 2))
            coh_w = float(np.max(np.abs(rec_mat - S_csc @ rec_mat[b_idx, :])))
            max_coh_err = max(max_coh_err, coh_w)
            neg_count += int(np.sum(rec_paths < -1.0e-12))
            total_vals += int(rec_paths.size)

            point_mean[w_idx] = np.mean(rec_paths, axis=0)
            q_mat = np.quantile(rec_paths, q=list(qs_sorted), axis=0)
            for q_pos, q_val in enumerate(qs_sorted):
                q_arrays[q_val][w_idx] = q_mat[q_pos]

            if actuals_for_crps is not None and win_crps is not None:
                win_crps.append(crps_empirical_fast(actuals_for_crps[w_idx], rec_paths, sample_axis=0))

            if keep_last_window_samples and w_idx == n_w - 1:
                last_samples = rec_paths.astype(np.float32, copy=True)

    cross_rate = quantile_crossing_rate(q_arrays)
    cross_count = 0
    for q_lo, q_hi in zip(qs_sorted[:-1], qs_sorted[1:], strict=True):
        cross_count += int(np.sum(q_arrays[q_lo] > q_arrays[q_hi] + 1.0e-12))

    neg_pct = float(neg_count) / float(total_vals) * 100.0 if total_vals > 0 else 0.0
    notes: dict[str, Any] = {
        "n_samples": n_samples,
        "sampler": sampler,
        "method": method,
    }
    if method == "mint_shrink_nonneg":
        notes["nonneg_solver"] = "fista_restart"

    return ProbabilisticResult(
        method=method,
        sampler=sampler,
        quantiles=q_arrays,
        point_mean=point_mean,
        sample_coherence_max_error=max_coh_err,
        negative_sample_count=neg_count,
        negative_sample_pct=round(neg_pct, 4),
        quantile_crossing_count=cross_count,
        quantile_crossing_rate=cross_rate,
        runtime_ms=prof.elapsed_ms,
        peak_ram_mb=prof.peak_ram_mb,
        last_window_samples=last_samples,
        window_crps=win_crps,
        notes=str(notes),
    )
