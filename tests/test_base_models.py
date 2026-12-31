"""Phase 2 unit tests for strictly causal features, SeasonalNaive, AutoETS, and Global LightGBM."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from reconciler.base_models import (
    _build_date_features,
    _extract_level_codes,
    build_causal_tabular_features_with_scale,
    run_auto_ets,
    run_global_lightgbm_quantiles,
    run_seasonal_naive,
)
from reconciler.hierarchy import HierarchyData, generate_rolling_windows


def _synthetic_hierarchy(t_len: int = 120, seed: int = 42) -> HierarchyData:
    rng = np.random.default_rng(seed)
    S_dense = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    b_idx = np.array([3, 4, 5, 6], dtype=np.int64)
    a_idx = np.array([0, 1, 2], dtype=np.int64)
    t = np.arange(t_len, dtype=np.float64)
    seasonal = 3.0 * np.sin(2.0 * np.pi * t / 7.0)
    B = np.maximum(0.0, 12.0 + seasonal[None, :] + rng.normal(0.0, 1.2, size=(4, t_len)))
    Y = S_dense @ B
    dates = np.arange("2025-01-01", "2025-01-01", dtype="datetime64[D]")
    dates = np.datetime64("2025-01-01") + np.arange(t_len)
    ids = ["Total", "Cat1", "Cat2", "A", "B", "C", "D"]
    tags = {
        "Total": np.array([0]),
        "Category": np.array([1, 2]),
        "Bottom SKU": b_idx,
    }
    return HierarchyData(
        name="SyntheticToy",
        S_sparse=sp.csc_matrix(S_dense),
        series_ids=ids,
        bottom_ids=["A", "B", "C", "D"],
        bottom_indices=b_idx,
        agg_indices=a_idx,
        tags=tags,
        dates=dates,
        Y=Y,
    )


def test_causal_features_future_spike_canary() -> None:
    """Changing future targets after cutoff MUST yield bit-for-bit identical features."""
    hier = _synthetic_hierarchy(t_len=90)
    cutoff = 60
    level_codes = _extract_level_codes(hier)
    date_feats = _build_date_features(hier.dates)
    s_mean = np.mean(hier.Y[:, : cutoff + 1], axis=1)
    s_std = np.std(hier.Y[:, : cutoff + 1], axis=1)

    X_clean = build_causal_tabular_features_with_scale(
        hier.Y, cutoff, horizon=7, level_codes=level_codes, date_feats=date_feats,
        series_mean_train=s_mean, series_std_train=s_std
    )

    Y_spiked = hier.Y.copy()
    Y_spiked[:, cutoff + 1 :] += 1.0e9
    X_spiked = build_causal_tabular_features_with_scale(
        Y_spiked, cutoff, horizon=7, level_codes=level_codes, date_feats=date_feats,
        series_mean_train=s_mean, series_std_train=s_std
    )
    assert np.array_equal(X_clean, X_spiked)


def test_seasonal_naive_auto_ets_and_lightgbm_run() -> None:
    hier = _synthetic_hierarchy(t_len=120)
    _, eval_wins = generate_rolling_windows(
        hier.dates, horizon=7, n_eval_windows=2, n_cal_windows=2, min_train_size=40
    )

    sn = run_seasonal_naive(hier, eval_wins, season_length=7)
    assert sn.point_forecasts.shape == (2, hier.m, 7)
    assert np.all(np.isfinite(sn.point_forecasts))

    ets = run_auto_ets(hier, eval_wins, season_length=7, n_jobs=1)
    assert ets.point_forecasts.shape == (2, hier.m, 7)
    assert np.all(np.isfinite(ets.point_forecasts))

    lgb_res = run_global_lightgbm_quantiles(
        hier, eval_wins, quantiles=(0.10, 0.50, 0.80, 0.90),
        seed=42, n_train_cutoffs=8, n_estimators=25, n_jobs=2
    )
    assert lgb_res.point_forecasts.shape == (2, hier.m, 7)
    assert set(lgb_res.quantile_forecasts.keys()) == {0.10, 0.50, 0.80, 0.90}
    assert np.all(np.isfinite(lgb_res.point_forecasts))
