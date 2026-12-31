"""Phase 2: Rolling-origin base forecasting models (SeasonalNaive, AutoETS, Global LightGBM)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from reconciler.hierarchy import (
    HierarchyData,
    TemporalWindow,
    assert_no_temporal_leakage,
    verify_historical_coherence,
)
from reconciler.profiler import profile_block


@dataclass
class BaseForecastResult:
    """Container for rolling-origin base forecasts and raw coherence/negativity audit."""

    model_name: str
    point_forecasts: np.ndarray  # (n_windows, m, h)
    actuals: np.ndarray  # (n_windows, m, h)
    residuals: np.ndarray  # actuals - point_forecasts
    window_cutoffs: list[str]
    val_dates: list[list[str]]
    raw_coherence_error_max: float
    raw_coherence_error_mean: float
    negative_forecast_count: int
    negative_forecast_pct: float
    quantile_crossing_count: int
    runtime_ms: float
    peak_ram_mb: float
    quantile_forecasts: dict[float, np.ndarray] = field(default_factory=dict)
    notes: str = ""


def audit_raw_forecasts(
    point_forecasts: np.ndarray,
    S: Any,
    bottom_indices: np.ndarray,
    quantile_forecasts: dict[float, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Audit raw un-reconciled forecasts for coherence violations, negatives, and crossings."""
    pf = np.asarray(point_forecasts, dtype=np.float64)
    errs: list[float] = []
    if pf.ndim == 2:
        recon = S @ pf[bottom_indices, :]
        errs.append(float(np.max(np.abs(pf - recon))))
    elif pf.ndim == 3:
        for w in range(pf.shape[0]):
            recon = S @ pf[w, bottom_indices, :]
            errs.append(float(np.max(np.abs(pf[w] - recon))))
    else:
        raise ValueError(f"Expected 2D or 3D point_forecasts, got shape {pf.shape}.")

    neg_count = int(np.sum(pf < 0.0))
    neg_pct = float(neg_count) / float(pf.size) * 100.0 if pf.size > 0 else 0.0

    cross_count = 0
    if quantile_forecasts:
        qs = sorted(quantile_forecasts.keys())
        for q_lo, q_hi in zip(qs[:-1], qs[1:], strict=True):
            cross_count += int(np.sum(quantile_forecasts[q_lo] > quantile_forecasts[q_hi] + 1.0e-12))

    return {
        "raw_coherence_error_max": float(max(errs)) if errs else 0.0,
        "raw_coherence_error_mean": float(np.mean(errs)) if errs else 0.0,
        "negative_forecast_count": neg_count,
        "negative_forecast_pct": round(neg_pct, 4),
        "quantile_crossing_count": cross_count,
    }


def _seasonal_naive_matrix(Y_train: np.ndarray, horizon: int, season_length: int) -> np.ndarray:
    """Vectorized SeasonalNaive multi-step forecast matching statsforecast convention."""
    m, t = Y_train.shape
    preds = np.empty((m, horizon), dtype=np.float64)
    for h_idx in range(horizon):
        if t >= season_length:
            # Matches repeating last full seasonal cycle
            offset = season_length - (h_idx % season_length)
            preds[:, h_idx] = Y_train[:, t - offset]
        else:
            preds[:, h_idx] = Y_train[:, -1]
    return preds


def run_seasonal_naive(
    hierarchy: HierarchyData,
    windows: list[TemporalWindow],
    season_length: int = 7,
) -> BaseForecastResult:
    """Generate leak-free rolling-origin SeasonalNaive forecasts for all series."""
    m = hierarchy.m
    h = windows[0].horizon
    n_w = len(windows)
    preds = np.empty((n_w, m, h), dtype=np.float64)
    actuals = np.empty((n_w, m, h), dtype=np.float64)

    with profile_block(f"seasonal_naive_{hierarchy.name}") as prof:
        for idx, win in enumerate(windows):
            assert_no_temporal_leakage(win.train_dates, win.val_dates)
            Y_tr = hierarchy.Y[:, win.train_start_idx : win.train_end_idx]
            Y_va = hierarchy.Y[:, win.val_start_idx : win.val_end_idx]
            preds[idx] = _seasonal_naive_matrix(Y_tr, win.horizon, season_length)
            actuals[idx] = Y_va

    audit = audit_raw_forecasts(preds, hierarchy.S_sparse, hierarchy.bottom_indices)
    return BaseForecastResult(
        model_name="SeasonalNaive",
        point_forecasts=preds,
        actuals=actuals,
        residuals=actuals - preds,
        window_cutoffs=[str(w.cutoff_date) for w in windows],
        val_dates=[[str(d) for d in w.val_dates] for w in windows],
        runtime_ms=prof.elapsed_ms,
        peak_ram_mb=prof.peak_ram_mb,
        **audit,
    )


def _infer_pandas_freq(dates: np.ndarray) -> str:
    if dates.size < 2:
        return "D"
    diffs = np.diff(dates.astype("datetime64[D]").astype(np.int64))
    med = int(np.median(diffs.astype(np.float64)))
    if med == 7:
        return "W"
    if 28 <= med <= 31:
        return "MS"
    return "D"


def run_auto_ets(
    hierarchy: HierarchyData,
    windows: list[TemporalWindow],
    season_length: int = 7,
    n_jobs: int = -1,
    subset_indices: np.ndarray | None = None,
    fallback_model: str = "seasonal_naive",
    model_spec: str = "ZZZ",
) -> BaseForecastResult:
    """Generate rolling-origin AutoETS forecasts via statsforecast.

    For large hierarchies where full AutoETS across every window is prohibitively slow,
    ``subset_indices`` allows running AutoETS on aggregates + sampled SKUs while falling
    back to SeasonalNaive on the remainder (explicitly logged in ``notes``).
    """
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS

    m = hierarchy.m
    h = windows[0].horizon
    n_w = len(windows)
    preds = np.empty((n_w, m, h), dtype=np.float64)
    actuals = np.empty((n_w, m, h), dtype=np.float64)
    freq = _infer_pandas_freq(hierarchy.dates)

    if subset_indices is not None:
        run_idx = np.unique(np.asarray(subset_indices, dtype=np.int64))
        notes = f"AutoETS fit on {run_idx.size}/{m} series; {fallback_model} on remainder."
    else:
        run_idx = np.arange(m, dtype=np.int64)
        notes = f"AutoETS fit on all {m}/{m} series."

    run_ids = [hierarchy.series_ids[i] for i in run_idx]
    id_to_pos = {hierarchy.series_ids[i]: int(i) for i in run_idx}

    with profile_block(f"auto_ets_{hierarchy.name}") as prof:
        for w_idx, win in enumerate(windows):
            assert_no_temporal_leakage(win.train_dates, win.val_dates)
            Y_tr_full = hierarchy.Y[:, win.train_start_idx : win.train_end_idx]
            Y_va_full = hierarchy.Y[:, win.val_start_idx : win.val_end_idx]
            actuals[w_idx] = Y_va_full

            # Initialize full matrix with SeasonalNaive fallback first
            preds[w_idx] = _seasonal_naive_matrix(Y_tr_full, win.horizon, season_length)

            tr_dates_pd = pd.to_datetime(win.train_dates)
            t_len = tr_dates_pd.shape[0]
            y_sub = Y_tr_full[run_idx, :]
            df_tr = pd.DataFrame(
                {
                    "unique_id": np.repeat(run_ids, t_len),
                    "ds": np.tile(tr_dates_pd, len(run_ids)),
                    "y": y_sub.reshape(-1),
                }
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sf = StatsForecast(
                    models=[AutoETS(season_length=season_length, model=model_spec)],
                    freq=freq,
                    n_jobs=n_jobs,
                )
                fc_df = sf.forecast(df=df_tr, h=win.horizon)

            fc_df = fc_df.sort_values(["unique_id", "ds"])
            for uid, grp in fc_df.groupby("unique_id", sort=False):
                pos = id_to_pos[str(uid)]
                vals = grp["AutoETS"].to_numpy(dtype=np.float64)
                if vals.size == win.horizon and np.all(np.isfinite(vals)):
                    preds[w_idx, pos, :] = vals

    audit = audit_raw_forecasts(preds, hierarchy.S_sparse, hierarchy.bottom_indices)
    return BaseForecastResult(
        model_name="AutoETS",
        point_forecasts=preds,
        actuals=actuals,
        residuals=actuals - preds,
        window_cutoffs=[str(w.cutoff_date) for w in windows],
        val_dates=[[str(d) for d in w.val_dates] for w in windows],
        runtime_ms=prof.elapsed_ms,
        peak_ram_mb=prof.peak_ram_mb,
        notes=notes,
        **audit,
    )


def _extract_level_codes(hierarchy: HierarchyData) -> np.ndarray:
    """Assign each series an integer hierarchy-level code (0=Total, increasing toward bottom)."""
    codes = np.full(hierarchy.m, len(hierarchy.tags), dtype=np.float32)
    # Assign bottom last so aggregate aliases stay distinct
    level_order = [k for k in hierarchy.tags if k != "Bottom SKU"]
    for code, level_name in enumerate(level_order):
        idx = hierarchy.tags[level_name]
        codes[idx] = float(code)
    codes[hierarchy.bottom_indices] = float(len(level_order))
    return codes


def _build_date_features(dates: np.ndarray, exog_df: pl.DataFrame | None = None) -> dict[str, np.ndarray]:
    """Compute strictly known calendar features for every date index."""
    pd_dates = pd.to_datetime(dates)
    dow = pd_dates.day_of_week.to_numpy(dtype=np.float32)
    dom = pd_dates.day.to_numpy(dtype=np.float32)
    month = pd_dates.month.to_numpy(dtype=np.float32)
    is_weekend = (dow >= 5.0).astype(np.float32)

    feats: dict[str, np.ndarray] = {
        "dow": dow,
        "dom": dom,
        "month": month,
        "is_weekend": is_weekend,
        "has_event": np.zeros(dates.size, dtype=np.float32),
        "snap_ca": np.zeros(dates.size, dtype=np.float32),
    }
    if exog_df is not None and "ds" in exog_df.columns and exog_df.height == dates.size:
        if "has_event_1" in exog_df.columns:
            e1 = exog_df["has_event_1"].to_numpy().astype(np.float32)
            e2 = (
                exog_df["has_event_2"].to_numpy().astype(np.float32)
                if "has_event_2" in exog_df.columns
                else np.zeros_like(e1)
            )
            feats["has_event"] = np.clip(e1 + e2, 0.0, 1.0)
        if "snap_CA" in exog_df.columns:
            feats["snap_ca"] = exog_df["snap_CA"].to_numpy().astype(np.float32)
    return feats


def build_causal_tabular_features(
    Y: np.ndarray,
    cutoff_idx: int,
    horizon: int,
    level_codes: np.ndarray,
    date_feats: dict[str, np.ndarray],
    series_mean_train: np.ndarray,
    series_std_train: np.ndarray,
    lags: tuple[int, ...] = (0, 1, 2, 6, 7, 13, 14, 21, 27, 28),
) -> np.ndarray:
    """Build strictly causal direct multi-step features anchored at cutoff t_c = cutoff_idx.

    Every autoregressive feature reads strictly from indices <= ``cutoff_idx`` (NEVER
    touching ``Y[:, cutoff_idx + 1:]``). Returns float32 array of shape ``(m * horizon, F)``.
    """
    m, t_total = Y.shape
    if cutoff_idx < 0 or cutoff_idx >= t_total:
        raise IndexError(f"cutoff_idx={cutoff_idx} out of range [0, {t_total - 1}].")

    # Precompute anchor-only stats (strictly <= cutoff_idx)
    lag_cols: list[np.ndarray] = []
    for lag in lags:
        src = max(0, cutoff_idx - lag)
        lag_cols.append(Y[:, src].astype(np.float32, copy=False))

    s7 = max(0, cutoff_idx - 6)
    win7 = Y[:, s7 : cutoff_idx + 1]
    rmean_7 = np.mean(win7, axis=1).astype(np.float32)
    rstd_7 = np.std(win7, axis=1).astype(np.float32)

    s28 = max(0, cutoff_idx - 27)
    win28 = Y[:, s28 : cutoff_idx + 1]
    rmean_28 = np.mean(win28, axis=1).astype(np.float32)
    rstd_28 = np.std(win28, axis=1).astype(np.float32)
    zero_rate_28 = np.mean(win28 == 0.0, axis=1).astype(np.float32)
    rmax_28 = np.max(win28, axis=1).astype(np.float32)

    # Note: 10 lags + 7 rolling/dow + 7 calendar + 1 level = 25 features
    n_feats = len(lags) + 15
    X_out = np.empty((m * horizon, n_feats), dtype=np.float32)

    for h_step in range(1, horizon + 1):
        row_start = (h_step - 1) * m
        row_end = row_start + m
        target_idx = min(cutoff_idx + h_step, date_feats["dow"].size - 1)

        # Past 4 same-day-of-week observations strictly <= cutoff_idx
        # First offset d >= 0 such that (target_idx - d) <= cutoff_idx and d % 7 == 0
        # For h_step in [1..7], target_idx - 7 <= cutoff_idx!
        same_dow_vals = []
        for k in (1, 2, 3, 4):
            src_dow = target_idx - 7 * k
            if 0 <= src_dow <= cutoff_idx:
                same_dow_vals.append(Y[:, src_dow])
        if same_dow_vals:
            same_dow_mean = np.mean(np.stack(same_dow_vals, axis=1), axis=1).astype(np.float32)
        else:
            same_dow_mean = rmean_7

        col = 0
        for arr in lag_cols:
            X_out[row_start:row_end, col] = arr
            col += 1
        X_out[row_start:row_end, col] = rmean_7
        col += 1
        X_out[row_start:row_end, col] = rstd_7
        col += 1
        X_out[row_start:row_end, col] = rmean_28
        col += 1
        X_out[row_start:row_end, col] = rstd_28
        col += 1
        X_out[row_start:row_end, col] = zero_rate_28
        col += 1
        X_out[row_start:row_end, col] = rmax_28
        col += 1
        X_out[row_start:row_end, col] = same_dow_mean
        col += 1
        X_out[row_start:row_end, col] = float(h_step)
        col += 1
        X_out[row_start:row_end, col] = float(date_feats["dow"][target_idx])
        col += 1
        X_out[row_start:row_end, col] = float(date_feats["dom"][target_idx])
        col += 1
        X_out[row_start:row_end, col] = float(date_feats["month"][target_idx])
        col += 1
        X_out[row_start:row_end, col] = float(date_feats["is_weekend"][target_idx])
        col += 1
        X_out[row_start:row_end, col] = float(date_feats["has_event"][target_idx])
        col += 1
        X_out[row_start:row_end, col] = float(date_feats["snap_ca"][target_idx])
        col += 1
        X_out[row_start:row_end, col] = level_codes

    return X_out


def build_causal_tabular_features_with_scale(
    Y: np.ndarray,
    cutoff_idx: int,
    horizon: int,
    level_codes: np.ndarray,
    date_feats: dict[str, np.ndarray],
    series_mean_train: np.ndarray,
    series_std_train: np.ndarray,
    lags: tuple[int, ...] = (0, 1, 2, 6, 7, 13, 14, 21, 27, 28),
) -> np.ndarray:
    """Strictly causal direct multi-step features including training-window series mean/std."""
    base = build_causal_tabular_features(
        Y=Y,
        cutoff_idx=cutoff_idx,
        horizon=horizon,
        level_codes=level_codes,
        date_feats=date_feats,
        series_mean_train=series_mean_train,
        series_std_train=series_std_train,
        lags=lags,
    )
    m = Y.shape[0]
    mean_col = np.tile(series_mean_train.astype(np.float32, copy=False), horizon)[:, None]
    std_col = np.tile(series_std_train.astype(np.float32, copy=False), horizon)[:, None]
    assert mean_col.shape[0] == m * horizon
    return np.hstack([base, mean_col, std_col])


def run_global_lightgbm_quantiles(
    hierarchy: HierarchyData,
    windows: list[TemporalWindow],
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.80, 0.90),
    seed: int = 42,
    n_train_cutoffs: int = 24,
    n_estimators: int = 120,
    max_samples_per_model: int = 350_000,
    n_jobs: int = -1,
) -> BaseForecastResult:
    """Train global direct multi-step LightGBM point (L2 mean) and quantile models.

    Strictly causal: for every rolling window, features and series mean/std read only
    indices < ``win.val_start_idx``; training targets lie strictly within train dates.
    """
    import lightgbm as lgb

    m = hierarchy.m
    h = windows[0].horizon
    n_w = len(windows)
    point_preds = np.empty((n_w, m, h), dtype=np.float64)
    q_preds: dict[float, np.ndarray] = {
        float(q): np.empty((n_w, m, h), dtype=np.float64) for q in quantiles
    }
    actuals = np.empty((n_w, m, h), dtype=np.float64)

    level_codes = _extract_level_codes(hierarchy)
    date_feats = _build_date_features(hierarchy.dates, hierarchy.exog_df)
    rng = np.random.default_rng(seed)

    # For large hierarchies, retrain once per window is still fast with float32 sampling
    with profile_block(f"global_lgbm_{hierarchy.name}") as prof:
        for w_idx, win in enumerate(windows):
            assert_no_temporal_leakage(win.train_dates, win.val_dates)
            t_train = win.train_end_idx
            Y_tr = hierarchy.Y[:, :t_train]
            actuals[w_idx] = hierarchy.Y[:, win.val_start_idx : win.val_end_idx]

            # Series scale computed strictly on training history
            s_mean = np.mean(Y_tr, axis=1).astype(np.float32)
            s_std = np.std(Y_tr, axis=1).astype(np.float32)

            # Anchor cutoffs such that target (cutoff + h) <= t_train - 1 (strictly inside train)
            max_cutoff = t_train - 1 - h
            min_cutoff = min(28, max(0, max_cutoff - 1))
            if max_cutoff < min_cutoff:
                # Tiny history fallback: SeasonalNaive
                sn = _seasonal_naive_matrix(Y_tr, h, season_length=7)
                point_preds[w_idx] = sn
                for q in q_preds:
                    q_preds[q][w_idx] = sn
                continue

            stride = max(1, (max_cutoff - min_cutoff) // max(1, n_train_cutoffs - 1))
            cutoffs = list(range(max_cutoff, min_cutoff - 1, -stride))[:n_train_cutoffs]
            cutoffs.sort()

            X_blocks: list[np.ndarray] = []
            y_blocks: list[np.ndarray] = []
            for c_idx in cutoffs:
                X_c = build_causal_tabular_features_with_scale(
                    Y=Y_tr,
                    cutoff_idx=c_idx,
                    horizon=h,
                    level_codes=level_codes,
                    date_feats=date_feats,
                    series_mean_train=s_mean,
                    series_std_train=s_std,
                )
                # Direct targets: stacked by horizon 1..h, each of length m
                y_c = np.concatenate(
                    [Y_tr[:, c_idx + step].astype(np.float32) for step in range(1, h + 1)]
                )
                X_blocks.append(X_c)
                y_blocks.append(y_c)

            X_train = np.vstack(X_blocks)
            y_train = np.concatenate(y_blocks)
            del X_blocks, y_blocks

            # Cap training rows deterministically for RAM/latency hygiene on M5
            if X_train.shape[0] > max_samples_per_model:
                sel = rng.choice(X_train.shape[0], size=max_samples_per_model, replace=False)
                X_train = X_train[sel]
                y_train = y_train[sel]

            # Normalize targets by (series_mean / series_std) is optional; raw scale + tree leaves
            # handles mixed magnitudes on Wiki2/M5 well when min_child_samples is small enough.
            # For better cross-level accuracy across Total (10k) and SKU (0.2), predict scaled delta
            # relative to same-DOW/rmean baseline? Better: divide by safe_scale = max(s_mean, 1.0)!
            # That keeps LightGBM strictly scale-invariant across Total, Store, Category, and SKU!
            scale_train = np.maximum(np.abs(X_train[:, -2]), 1.0)
            y_train_scaled = y_train / scale_train

            # Test feature matrix strictly anchored at t_train - 1
            X_test = build_causal_tabular_features_with_scale(
                Y=Y_tr,
                cutoff_idx=t_train - 1,
                horizon=h,
                level_codes=level_codes,
                date_feats=date_feats,
                series_mean_train=s_mean,
                series_std_train=s_std,
            )
            scale_test = np.maximum(np.abs(X_test[:, -2]), 1.0)

            common_params: dict[str, Any] = {
                "n_estimators": n_estimators,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_child_samples": min(30, max(5, X_train.shape[0] // 50)),
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "random_state": seed + w_idx,
                "deterministic": True,
                "force_col_wise": True,
                "n_jobs": n_jobs,
                "verbose": -1,
            }

            # Point model targeting conditional mean (L2)
            model_mean = lgb.LGBMRegressor(objective="regression", **common_params)
            model_mean.fit(X_train, y_train_scaled)
            pred_mean_flat = model_mean.predict(X_test) * scale_test
            point_preds[w_idx] = pred_mean_flat.reshape(h, m).T

            for q in quantiles:
                qf = float(q)
                model_q = lgb.LGBMRegressor(objective="quantile", alpha=qf, **common_params)
                model_q.fit(X_train, y_train_scaled)
                pred_q_flat = model_q.predict(X_test) * scale_test
                q_preds[qf][w_idx] = pred_q_flat.reshape(h, m).T

    audit = audit_raw_forecasts(
        point_preds, hierarchy.S_sparse, hierarchy.bottom_indices, quantile_forecasts=q_preds
    )
    # Note: verify historical coherence of actuals as sanity assertion
    for w_idx in range(n_w):
        verify_historical_coherence(
            actuals[w_idx], hierarchy.S_sparse, hierarchy.bottom_indices, atol=1.0e-8
        )

    return BaseForecastResult(
        model_name="GlobalLightGBM",
        point_forecasts=point_preds,
        actuals=actuals,
        residuals=actuals - point_preds,
        window_cutoffs=[str(w.cutoff_date) for w in windows],
        val_dates=[[str(d) for d in w.val_dates] for w in windows],
        quantile_forecasts=q_preds,
        runtime_ms=prof.elapsed_ms,
        peak_ram_mb=prof.peak_ram_mb,
        notes=(
            f"Scale-normalized direct multi-step LightGBM (seed={seed}, "
            f"n_train_cutoffs={n_train_cutoffs}, n_estimators={n_estimators})."
        ),
        **audit,
    )
