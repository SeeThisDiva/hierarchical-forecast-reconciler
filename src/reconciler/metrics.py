"""Phase 6: Hierarchical point and probabilistic forecast accuracy metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from reconciler.hierarchy import HierarchyData


@dataclass(frozen=True)
class LevelMetrics:
    level: str
    n_series: int
    rmse: float
    mase_mean: float | None
    mase_median: float | None
    zero_scale_series_count: int
    pinball_mean: float | None = None
    crps_mean: float | None = None
    coverage_80: float | None = None
    quantile_crossing_rate: float | None = None


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error over finite aligned arrays."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")
    if yt.size == 0:
        raise ValueError("Cannot compute RMSE on empty arrays.")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    seasonality: int = 7,
) -> dict[str, Any]:
    """Compute Mean Absolute Scaled Error with explicit zero-scale handling.

    Supports ``y_true`` and ``y_pred`` of shape ``(m, h)`` or ``(n_windows, m, h)``,
    and ``y_train`` of shape ``(m, T_train)``.
    Zero-scale constant series (seasonal naive MAE == 0) are excluded from the finite
    mean and explicitly counted in ``zero_scale_series_count`` instead of emitting NaN/Inf.
    """
    if seasonality <= 0:
        raise ValueError(f"seasonality must be positive, got {seasonality}.")

    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    tr = np.asarray(y_train, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")
    if tr.ndim != 2:
        raise ValueError(f"y_train must be 2D (m, T), got shape {tr.shape}.")
    if tr.shape[1] <= seasonality:
        raise ValueError(
            f"y_train length ({tr.shape[1]}) must exceed seasonality ({seasonality})."
        )

    if yt.ndim == 2:
        mae_per_series = np.mean(np.abs(yt - yp), axis=1)
    elif yt.ndim == 3:
        mae_per_series = np.mean(np.abs(yt - yp), axis=(0, 2))
    else:
        raise ValueError(f"Expected 2D or 3D y_true, got shape {yt.shape}.")

    if mae_per_series.shape[0] != tr.shape[0]:
        raise ValueError(
            f"Series count mismatch: forecast ({mae_per_series.shape[0]}) vs train ({tr.shape[0]})."
        )

    scale = np.mean(np.abs(tr[:, seasonality:] - tr[:, :-seasonality]), axis=1)
    valid_mask = scale > 0.0
    zero_scale_count = int(np.sum(~valid_mask))

    per_series = np.full(tr.shape[0], np.nan, dtype=np.float64)
    per_series[valid_mask] = mae_per_series[valid_mask] / scale[valid_mask]

    valid_vals = per_series[valid_mask]
    return {
        "per_series": per_series,
        "mase_mean": float(np.mean(valid_vals)) if valid_vals.size > 0 else None,
        "mase_median": float(np.median(valid_vals)) if valid_vals.size > 0 else None,
        "valid_series_count": int(valid_vals.size),
        "zero_scale_series_count": zero_scale_count,
    }


def pinball_loss(y_true: np.ndarray, y_pred_q: np.ndarray, quantile: float) -> float:
    """Pinball (quantile) loss: mean(max(q*(y - y_q), (q - 1)*(y - y_q)))."""
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}.")
    yt = np.asarray(y_true, dtype=np.float64)
    yq = np.asarray(y_pred_q, dtype=np.float64)
    if yt.shape != yq.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred_q {yq.shape}.")
    diff = yt - yq
    loss = np.maximum(quantile * diff, (quantile - 1.0) * diff)
    return float(np.mean(loss))


def multi_quantile_pinball(
    y_true: np.ndarray,
    quantile_preds: dict[float, np.ndarray],
) -> dict[str, Any]:
    """Compute per-quantile and mean Pinball Loss."""
    if not quantile_preds:
        raise ValueError("quantile_preds must be non-empty.")
    per_q: dict[float, float] = {}
    for q in sorted(quantile_preds.keys()):
        per_q[float(q)] = pinball_loss(y_true, quantile_preds[q], float(q))
    return {
        "per_quantile": per_q,
        "mean": float(np.mean(list(per_q.values()))),
    }


def crps_empirical(y_true: np.ndarray, samples: np.ndarray, sample_axis: int = 0) -> float:
    """Exact O(B log B) empirical Continuous Ranked Probability Score (CRPS).

    Uses the sorted-sample identity:
        CRPS(x_{1..B}, y) = (1/B) sum_i |x_i - y| - (1/B^2) sum_{i=1}^B (2i - B - 1) x_(i)
    where x_(i) are sorted ascending and i is 1-indexed.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    xs = np.asarray(samples, dtype=np.float64)
    if xs.ndim != yt.ndim + 1:
        raise ValueError(
            f"samples ndim ({xs.ndim}) must equal y_true ndim + 1 ({yt.ndim + 1})."
        )
    moved = np.moveaxis(xs, sample_axis, 0)
    if moved.shape[1:] != yt.shape:
        raise ValueError(
            f"Sample spatial shape {moved.shape[1:]} does not match y_true shape {yt.shape}."
        )
    b = int(moved.shape[0])
    if b <= 0:
        raise ValueError("Sample size B must be positive.")

    term1 = np.mean(np.abs(moved - yt[None, ...]), axis=0)
    sorted_x = np.sort(moved, axis=0)
    weights = (2.0 * np.arange(1, b + 1, dtype=np.float64) - b - 1.0) / (float(b) * float(b))
    # Broadcast weights across all trailing dimensions.
    w_shape = (b,) + (1,) * yt.ndim
    term2 = np.sum(weights.reshape(w_shape) * sorted_x, axis=0)
    crps_vals = np.maximum(0.0, term1 - term2)
    return float(np.mean(crps_vals))


def empirical_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of observations falling inside [lower, upper] inclusive."""
    yt = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if yt.shape != lo.shape or yt.shape != hi.shape:
        raise ValueError("y_true, lower, and upper must have identical shapes.")
    return float(np.mean((yt >= lo) & (yt <= hi)))


def quantile_crossing_rate(quantile_preds: dict[float, np.ndarray], atol: float = 1.0e-12) -> float:
    """Fraction of adjacent quantile pairs exhibiting crossing (q_lo > q_hi + atol)."""
    qs = sorted(quantile_preds.keys())
    if len(qs) < 2:
        return 0.0
    total_violations = 0
    total_pairs = 0
    for q_lo, q_hi in zip(qs[:-1], qs[1:], strict=True):
        lo = np.asarray(quantile_preds[q_lo], dtype=np.float64)
        hi = np.asarray(quantile_preds[q_hi], dtype=np.float64)
        if lo.shape != hi.shape:
            raise ValueError(f"Quantile shape mismatch: {q_lo} {lo.shape} vs {q_hi} {hi.shape}.")
        total_violations += int(np.sum(lo > hi + atol))
        total_pairs += int(lo.size)
    return float(total_violations) / float(total_pairs) if total_pairs > 0 else 0.0


def evaluate_by_level(
    y_true: np.ndarray,
    y_pred_point: np.ndarray,
    y_train: np.ndarray,
    hierarchy: HierarchyData,
    quantile_preds: dict[float, np.ndarray] | None = None,
    samples: np.ndarray | None = None,
    sample_axis: int = 1,
    seasonality: int = 7,
) -> list[dict[str, Any]]:
    """Evaluate point and probabilistic metrics broken down by hierarchy level + SKU sparsity."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred_point, dtype=np.float64)
    tr = np.asarray(y_train, dtype=np.float64)
    series_axis = 1 if yt.ndim == 3 else 0

    def _slice_series(arr: np.ndarray, idx: np.ndarray, axis: int) -> np.ndarray:
        return np.take(arr, idx, axis=axis)

    groups: list[tuple[str, np.ndarray]] = [
        (level, idx) for level, idx in hierarchy.tags.items() if idx.size > 0
    ]

    # Add honest intermittent vs smooth SKU breakdown on bottom series.
    b_idx = hierarchy.bottom_indices
    zero_rates = np.mean(tr[b_idx, :] == 0.0, axis=1)
    intermittent_idx = b_idx[zero_rates > 0.5]
    smooth_idx = b_idx[zero_rates <= 0.5]
    if intermittent_idx.size > 0:
        groups.append(("Bottom SKU (Intermittent >50% zeros)", intermittent_idx))
    if smooth_idx.size > 0:
        groups.append(("Bottom SKU (Smooth <=50% zeros)", smooth_idx))

    from reconciler._native import crps_empirical_fast

    rows: list[dict[str, Any]] = []
    for level_name, idx in groups:
        yt_l = _slice_series(yt, idx, series_axis)
        yp_l = _slice_series(yp, idx, series_axis)
        tr_l = tr[idx, :]
        mase_info = mase(yt_l, yp_l, tr_l, seasonality=seasonality)

        pinball_mean: float | None = None
        cov_80: float | None = None
        cross_rate: float | None = None
        if quantile_preds:
            q_sub = {q: _slice_series(arr, idx, series_axis) for q, arr in quantile_preds.items()}
            pinball_mean = multi_quantile_pinball(yt_l, q_sub)["mean"]
            cross_rate = quantile_crossing_rate(q_sub)
            if 0.10 in q_sub and 0.90 in q_sub:
                cov_80 = empirical_coverage(yt_l, q_sub[0.10], q_sub[0.90])

        crps_val: float | None = None
        if samples is not None:
            s_axis = sample_axis
            s_series_axis = series_axis + (1 if s_axis <= series_axis else 0)
            s_sub = np.take(samples, idx, axis=s_series_axis)
            crps_val = crps_empirical_fast(yt_l, s_sub, sample_axis=s_axis)

        rows.append(
            {
                "level": level_name,
                "n_series": int(idx.size),
                "rmse": round(rmse(yt_l, yp_l), 6),
                "mase_mean": (
                    round(mase_info["mase_mean"], 6) if mase_info["mase_mean"] is not None else None
                ),
                "mase_median": (
                    round(mase_info["mase_median"], 6)
                    if mase_info["mase_median"] is not None
                    else None
                ),
                "zero_scale_series_count": mase_info["zero_scale_series_count"],
                "pinball_mean": round(pinball_mean, 6) if pinball_mean is not None else None,
                "crps_mean": round(crps_val, 6) if crps_val is not None else None,
                "coverage_80": round(cov_80, 6) if cov_80 is not None else None,
                "quantile_crossing_rate": round(cross_rate, 6) if cross_rate is not None else None,
            }
        )
    return rows
