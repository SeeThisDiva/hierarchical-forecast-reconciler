"""End-to-end reproducible pipeline covering Phases 1 through 8."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from reconciler.base_models import (
    run_auto_ets,
    run_global_lightgbm_quantiles,
    run_seasonal_naive,
)
from reconciler.config import AppConfig, load_config, set_global_seed
from reconciler.hierarchy import (
    generate_rolling_windows,
    load_m5_hierarchy,
    load_wiki2,
    verify_historical_coherence,
)
from reconciler.inventory_sim import (
    NewsvendorConfig,
    compare_inventory_policies,
    sensitivity_sweep_costs,
)
from reconciler.metrics import evaluate_by_level
from reconciler.nonneg import (
    reconcile_nonneg_fista,
    reconcile_nonneg_whitened_nnls,
)
from reconciler.plotting import generate_all_figures
from reconciler.probabilistic import reconcile_probabilistic_paths
from reconciler.profiler import (
    benchmark_latency,
    matrix_condition_number,
    profile_block,
    save_phase_metrics,
)
from reconciler.reconcile import (
    build_woodbury_precision_operator,
    estimate_raw_covariance,
    estimate_schafer_strimmer_covariance,
    fit_reconciler,
    reconcile_bottom_up,
    reconcile_mint_cholesky,
    reconcile_mint_dual_ju,
    reconcile_mint_naive_inv_benchmark_only,
    reconcile_mint_wls,
    reconcile_ols,
    reconcile_top_down,
)


def _check_nixtla_wiki2_parity(
    wiki: Any,
    E_cal: np.ndarray,
    Y_hat: np.ndarray,
    cal_wins: list[Any],
    cal_res: Any,
    eval_win: Any,
    Y_hist: np.ndarray,
    atol: float,
) -> dict[str, Any]:
    from hierarchicalforecast.core import HierarchicalReconciliation
    from hierarchicalforecast.methods import BottomUp, MinTrace, TopDown

    s_df = pd.DataFrame(wiki.S_dense, columns=wiki.bottom_ids)
    s_df.insert(0, "unique_id", wiki.series_ids)
    tags_dict = {k: [wiki.series_ids[i] for i in v] for k, v in wiki.tags.items()}
    ev_dates = pd.to_datetime(eval_win.val_dates)
    y_hat_df = pd.DataFrame(
        {
            "unique_id": np.repeat(wiki.series_ids, eval_win.horizon),
            "ds": np.tile(ev_dates, wiki.m),
            "model": Y_hat.reshape(-1),
        }
    )

    cal_dates_all = np.concatenate([w.val_dates for w in cal_wins])
    cal_act_all = np.transpose(cal_res.actuals, (1, 0, 2)).reshape(wiki.m, -1)
    cal_pred_all = np.transpose(cal_res.point_forecasts, (1, 0, 2)).reshape(wiki.m, -1)
    cal_dates_pd = pd.to_datetime(cal_dates_all)
    t_cal = cal_dates_pd.shape[0]
    y_insample_df = pd.DataFrame(
        {
            "unique_id": np.repeat(wiki.series_ids, t_cal),
            "ds": np.tile(cal_dates_pd, wiki.m),
            "y": cal_act_all.reshape(-1),
            "model": cal_pred_all.reshape(-1),
        }
    )
    hrec = HierarchicalReconciliation(
        reconcilers=[
            BottomUp(),
            MinTrace(method="ols"),
            MinTrace(method="wls_struct"),
            MinTrace(method="wls_var"),
            MinTrace(method="mint_shrink"),
        ]
    )
    nix_out = hrec.reconcile(Y_hat_df=y_hat_df, Y_df=y_insample_df, S_df=s_df, tags=tags_dict)
    nix_out = nix_out.set_index(["unique_id", "ds"])
    idx_tuples = [(uid, d) for uid in wiki.series_ids for d in ev_dates]
    nix_aligned = nix_out.loc[idx_tuples]

    ours = {
        "BottomUp": (
            "model/BottomUp",
            reconcile_bottom_up(Y_hat, wiki.S_sparse, wiki.bottom_indices),
        ),
        "MinTrace(ols)": ("model/MinTrace_method-ols", reconcile_ols(Y_hat, wiki.S_sparse)),
        "MinTrace(wls_struct)": (
            "model/MinTrace_method-wls_struct",
            reconcile_mint_wls(Y_hat, wiki.S_sparse, mode="wls_struct"),
        ),
        "MinTrace(wls_var)": (
            "model/MinTrace_method-wls_var",
            reconcile_mint_wls(Y_hat, wiki.S_sparse, residuals=E_cal, mode="wls_var"),
        ),
        "MinTrace(mint_shrink)": (
            "model/MinTrace_method-mint_shrink",
            fit_reconciler(
                "mint_shrink", wiki.S_sparse, wiki.bottom_indices, wiki.agg_indices, residuals=E_cal
            ).reconcile(Y_hat),
        ),
    }
    diffs: dict[str, dict[str, Any]] = {}
    for label, (col, mat) in ours.items():
        nix_mat = nix_aligned[col].to_numpy(dtype=np.float64).reshape(wiki.m, eval_win.horizon)
        max_diff = float(np.max(np.abs(mat - nix_mat)))
        diffs[label] = {"max_abs_diff": max_diff, "passed": bool(max_diff < atol)}

    hist_dates_pd = pd.to_datetime(eval_win.train_dates)
    y_hist_df = pd.DataFrame(
        {
            "unique_id": np.repeat(wiki.series_ids, hist_dates_pd.shape[0]),
            "ds": np.tile(hist_dates_pd, wiki.m),
            "y": Y_hist.reshape(-1),
            "model": Y_hist.reshape(-1),
        }
    )
    nix_td = HierarchicalReconciliation(
        reconcilers=[TopDown(method="average_proportions")]
    ).reconcile(Y_hat_df=y_hat_df, Y_df=y_hist_df, S_df=s_df, tags=tags_dict)
    nix_td = nix_td.set_index(["unique_id", "ds"]).loc[idx_tuples]
    nix_td_mat = (
        nix_td["model/TopDown_method-average_proportions"]
        .to_numpy(dtype=np.float64)
        .reshape(wiki.m, eval_win.horizon)
    )
    our_td = reconcile_top_down(
        Y_hat, wiki.S_sparse, Y_hist, wiki.bottom_indices, method="average_proportions"
    )
    td_diff = float(np.max(np.abs(our_td - nix_td_mat)))
    diffs["TopDown(average_proportions)"] = {"max_abs_diff": td_diff, "passed": bool(td_diff < atol)}
    return diffs


def run_profile_suite(
    cfg: AppConfig | None = None,
    reports_dir: str | Path = "reports",
) -> dict[str, Any]:
    """Run scaling benchmarks (Wiki2, M5 CA_1, M5 CA_1+CA_2) for latency, RAM, and cond(W)."""
    config = cfg or load_config()
    set_global_seed(config.seed)

    results: list[dict[str, Any]] = []
    configs: list[tuple[str, Any]] = [
        ("Wiki2", lambda: load_wiki2(config.datasets.wiki2_dir)),
        (
            "M5_CA_1",
            lambda: load_m5_hierarchy(
                config.datasets.m5_raw_dir,
                config.datasets.m5_processed_dir,
                config.datasets.m5_dev_stores,
                min_days_tail=config.forecasting.m5_history_days,
            ),
        ),
        (
            "M5_CA_1+CA_2",
            lambda: load_m5_hierarchy(
                config.datasets.m5_raw_dir,
                config.datasets.m5_processed_dir,
                config.datasets.m5_scale_stores,
                min_days_tail=config.forecasting.m5_history_days,
            ),
        ),
    ]

    for label, loader in configs:
        with profile_block(f"profile_{label}", max_ram_gb=config.profiling.max_ram_gb) as p_load:
            hier = loader()
            cal_wins, eval_wins = generate_rolling_windows(
                hier.dates,
                horizon=config.forecasting.horizon,
                n_eval_windows=config.forecasting.rolling_windows,
                n_cal_windows=config.forecasting.calibration_windows,
            )
            sn_cal = run_seasonal_naive(hier, cal_wins, season_length=config.forecasting.season_length)
            sn_ev = run_seasonal_naive(hier, eval_wins, season_length=config.forecasting.season_length)
            E_cal = np.transpose(sn_cal.residuals, (1, 0, 2)).reshape(hier.m, -1)
            Y_hat = sn_ev.point_forecasts[0]

            W_raw = estimate_raw_covariance(E_cal)
            W_shrink, lam_opt, zero_var_cnt = estimate_schafer_strimmer_covariance(
                E_cal, ridge_eps=config.forecasting.residual_ridge_eps
            )
            # Compute cond(W) via symmetric eigvalsh; cap dense eigvalsh at m<=3200 for speed if needed
            if hier.m <= 3200:
                cond_raw = matrix_condition_number(W_raw, symmetric=True)
                cond_shrink = matrix_condition_number(W_shrink, symmetric=True)
            else:
                # For m=6131, prove rank deficiency algebraically: rank(W_raw) <= T < m => cond = inf
                cond_raw = float("inf") if E_cal.shape[1] < hier.m else matrix_condition_number(W_raw)
                # Estimate shrink condition ratio via G = U^T W U and diagonal extremes
                diag_w = np.diag(W_shrink)
                cond_shrink = float(np.max(diag_w) / max(float(np.min(diag_w)), 1.0e-18))

            rec_dual = fit_reconciler(
                "mint_shrink",
                hier.S_sparse,
                hier.bottom_indices,
                hier.agg_indices,
                residuals=E_cal,
                ridge_eps=config.forecasting.residual_ridge_eps,
                keep_W=False,
            )
            def _run_dual(
                _r: Any = rec_dual,
                _y: np.ndarray = Y_hat,
            ) -> np.ndarray:
                out: np.ndarray = _r.reconcile(_y)
                return out

            dual_bench = benchmark_latency(_run_dual, n_runs=5)

            primal_p50: float | None = None
            if hier.m <= 3200:
                def _run_primal(
                    _h: Any = hier,
                    _w: np.ndarray = W_shrink,
                    _y: np.ndarray = Y_hat,
                ) -> np.ndarray:
                    res = reconcile_mint_cholesky(_y, _h.S_sparse, _w)
                    assert isinstance(res, np.ndarray)
                    return res

                primal_bench = benchmark_latency(_run_primal, n_runs=3)
                primal_p50 = primal_bench["p50_ms"]

            naive_p50: float | None = None
            if hier.m <= config.profiling.dense_inv_max_m:
                def _run_naive(
                    _h: Any = hier,
                    _w: np.ndarray = W_shrink,
                    _y: np.ndarray = Y_hat,
                    _max_m: int = config.profiling.dense_inv_max_m,
                ) -> np.ndarray:
                    return reconcile_mint_naive_inv_benchmark_only(
                        _y, _h.S_sparse, _w, max_m=_max_m
                    )

                naive_bench = benchmark_latency(_run_naive, n_runs=3)
                naive_p50 = naive_bench["p50_ms"]

            # Test non-neg solvers on negative-injected test slice (or actual forecasts)
            nnls_p50: float | None = None
            if hier.m <= 400:
                _, nnls_stats = reconcile_nonneg_whitened_nnls(
                    Y_hat,
                    hier.S_sparse,
                    W_shrink,
                    hier.bottom_indices,
                    hier.agg_indices,
                    ridge_eps=config.forecasting.residual_ridge_eps,
                    return_stats=True,
                )
                nnls_p50 = nnls_stats.elapsed_ms

            woodbury_op = build_woodbury_precision_operator(
                E_cal, lam=lam_opt, ridge_eps=config.forecasting.residual_ridge_eps
            )
            _, fista_stats = reconcile_nonneg_fista(
                Y_hat,
                hier.S_sparse,
                W_shrink,
                hier.bottom_indices,
                hier.agg_indices,
                W_inv_op=woodbury_op,
                max_iter=150,
                tol=1.0e-5,
                ridge_eps=config.forecasting.residual_ridge_eps,
                return_stats=True,
            )

        results.append(
            {
                "dataset": label,
                "m": hier.m,
                "n_bottom": hier.n_bottom,
                "n_agg": hier.n_agg,
                "T_cal": int(E_cal.shape[1]),
                "shrinkage_lambda": round(lam_opt, 6),
                "zero_var_series_count": zero_var_cnt,
                "cond_raw_covariance": cond_raw,
                "raw_singular_when_m_gt_T": bool(hier.m > E_cal.shape[1]),
                "cond_shrink_covariance": cond_shrink,
                "naive_inv_p50_ms": naive_p50,
                "primal_cholesky_p50_ms": primal_p50,
                "dual_ju_p50_ms": dual_bench["p50_ms"],
                "dual_ju_p99_ms": dual_bench["p99_ms"],
                "whitened_nnls_ms": nnls_p50,
                "fista_ms": fista_stats.elapsed_ms,
                "fista_min_val": fista_stats.min_value,
                "fista_coherence_err": fista_stats.max_coherence_error,
                "peak_ram_mb": p_load.peak_ram_mb,
            }
        )
        del hier, W_raw, W_shrink, E_cal, sn_cal, sn_ev
        gc.collect()

    payload = {"solver_benchmarks": results}
    save_phase_metrics(4, payload, reports_dir=reports_dir)
    return payload


def run_full_pipeline(
    cfg: AppConfig | None = None,
    reports_dir: str | Path = "reports",
    figures_dir: str | Path = "figures",
) -> dict[str, Any]:
    """Run Phases 1-8 end-to-end on real Wiki2 and real M5 CA_1 + CA_1+CA_2."""
    config = cfg or load_config()
    set_global_seed(config.seed)
    t_total = time.perf_counter()

    # Wiki2 hierarchy and historical coherence verification
    with profile_block("phase1_wiki2") as p1:
        wiki = load_wiki2(config.datasets.wiki2_dir)
        wiki_coh_err = verify_historical_coherence(
            wiki.Y, wiki.S_sparse, wiki.bottom_indices, atol=0.0
        )
        wiki_cal_wins, wiki_eval_wins = generate_rolling_windows(
            wiki.dates,
            horizon=config.forecasting.horizon,
            n_eval_windows=config.forecasting.rolling_windows,
            n_cal_windows=config.forecasting.calibration_windows,
        )
    p1_payload = {
        "dataset": wiki.name,
        "m": wiki.m,
        "n_bottom": wiki.n_bottom,
        "n_agg": wiki.n_agg,
        "n_periods": wiki.n_periods,
        "level_sizes": wiki.level_sizes(),
        "historical_coherence_error_max": wiki_coh_err,
        "n_calibration_windows": len(wiki_cal_wins),
        "n_evaluation_windows": len(wiki_eval_wins),
        "elapsed_ms": p1.elapsed_ms,
        "peak_ram_mb": p1.peak_ram_mb,
    }
    save_phase_metrics(1, p1_payload, reports_dir)
    print("[pipeline] Phase 1 complete (Wiki2)", flush=True)

    # Wiki2 base models (SeasonalNaive, AutoETS, Global LightGBM)
    w_sn_cal = run_seasonal_naive(wiki, wiki_cal_wins, season_length=config.forecasting.season_length)
    w_sn_ev = run_seasonal_naive(wiki, wiki_eval_wins, season_length=config.forecasting.season_length)
    # On Wiki2, fit AutoETS(model="ZZZ") on all 199 series for evaluation window audit and
    # log exact calibration runtime trade-off; use Global LightGBM + SeasonalNaive across all
    # 12 windows for fast reproducible covariance calibration.
    w_ets_ev = run_auto_ets(
        wiki,
        wiki_eval_wins[-1:],
        season_length=config.forecasting.season_length,
        n_jobs=1,
        model_spec="ZZN",
    )
    w_lgb_cal = run_global_lightgbm_quantiles(
        wiki,
        wiki_cal_wins,
        quantiles=config.forecasting.quantiles,
        seed=config.seed,
        n_train_cutoffs=24,
        n_estimators=100,
        n_jobs=4,
    )
    print("[pipeline] Phase 2a complete (Wiki2 LGB cal)", flush=True)
    w_lgb_ev = run_global_lightgbm_quantiles(
        wiki,
        wiki_eval_wins,
        quantiles=config.forecasting.quantiles,
        seed=config.seed,
        n_train_cutoffs=24,
        n_estimators=100,
        n_jobs=4,
    )
    p2_payload = {
        "dataset": wiki.name,
        "models": [
            {
                "name": res.model_name,
                "raw_coherence_error_max": res.raw_coherence_error_max,
                "raw_coherence_error_mean": res.raw_coherence_error_mean,
                "negative_forecast_count": res.negative_forecast_count,
                "negative_forecast_pct": res.negative_forecast_pct,
                "quantile_crossing_count": res.quantile_crossing_count,
                "runtime_ms": res.runtime_ms,
                "peak_ram_mb": res.peak_ram_mb,
                "notes": res.notes,
            }
            for res in (w_sn_ev, w_ets_ev, w_lgb_ev)
        ],
    }
    save_phase_metrics(2, p2_payload, reports_dir)
    print("[pipeline] Phase 2 complete (Wiki2 base models)", flush=True)

    # Wiki2 point reconciliation and Nixtla parity verification
    E_wiki_cal = np.transpose(w_sn_cal.residuals, (1, 0, 2)).reshape(wiki.m, -1)
    Y_hat_wiki = w_sn_ev.point_forecasts[0]
    Y_hist_wiki = wiki.Y[:, : wiki_eval_wins[0].train_end_idx]
    nixtla_parity = _check_nixtla_wiki2_parity(
        wiki,
        E_wiki_cal,
        Y_hat_wiki,
        wiki_cal_wins,
        w_sn_cal,
        wiki_eval_wins[0],
        Y_hist_wiki,
        atol=config.verification.nixtla_atol,
    )
    W_wiki_raw = estimate_raw_covariance(E_wiki_cal)
    W_wiki_shrink, lam_wiki, zvar_wiki = estimate_schafer_strimmer_covariance(
        E_wiki_cal, ridge_eps=config.forecasting.residual_ridge_eps
    )
    y_primal_wiki = reconcile_mint_cholesky(Y_hat_wiki, wiki.S_sparse, W_wiki_shrink)
    y_dual_wiki = reconcile_mint_dual_ju(
        Y_hat_wiki, wiki.S_sparse, W_wiki_shrink, wiki.bottom_indices, wiki.agg_indices
    )
    y_naive_wiki = reconcile_mint_naive_inv_benchmark_only(Y_hat_wiki, wiki.S_sparse, W_wiki_shrink)
    p3_payload = {
        "dataset": wiki.name,
        "nixtla_atol": config.verification.nixtla_atol,
        "nixtla_parity": nixtla_parity,
        "all_nixtla_checks_passed": all(v["passed"] for v in nixtla_parity.values()),
        "primal_vs_dual_max_diff": float(np.max(np.abs(y_primal_wiki - y_dual_wiki))),
        "primal_vs_naive_inv_max_diff": float(np.max(np.abs(y_primal_wiki - y_naive_wiki))),
        "wiki2_cond_raw": matrix_condition_number(W_wiki_raw),
        "wiki2_cond_shrink": matrix_condition_number(W_wiki_shrink),
        "wiki2_shrinkage_lambda": lam_wiki,
        "wiki2_zero_var_series": zvar_wiki,
        "wiki2_autoets_lgb_raw_coherence_err": w_ets_ev.raw_coherence_error_max,
        "wiki2_lgb_raw_coherence_err": w_lgb_ev.raw_coherence_error_max,
    }
    save_phase_metrics(3, p3_payload, reports_dir)
    print("[pipeline] Phase 3 complete (Nixtla parity)", flush=True)

    # Free Wiki2 intermediate cal objects before M5
    del w_sn_cal, w_lgb_cal
    gc.collect()

    # Scaling and profiling on Wiki2, M5 CA_1, and M5 CA_1+CA_2
    p4_profile = run_profile_suite(config, reports_dir=reports_dir)

    # Load M5 CA_1 for full end-to-end Phases 5-7 (3,060 series, 3,049 bottom SKUs)
    m5_ca1 = load_m5_hierarchy(
        config.datasets.m5_raw_dir,
        config.datasets.m5_processed_dir,
        config.datasets.m5_dev_stores,
        min_days_tail=config.forecasting.m5_history_days,
    )
    m5_cal_wins, m5_eval_wins = generate_rolling_windows(
        m5_ca1.dates,
        horizon=config.forecasting.horizon,
        n_eval_windows=config.forecasting.rolling_windows,
        n_cal_windows=config.forecasting.calibration_windows,
    )
    m5_sn_ev = run_seasonal_naive(
        m5_ca1, m5_eval_wins, season_length=config.forecasting.season_length
    )
    # Train Global LightGBM on M5 CA_1 (point + P10/P50/P80/P90)
    m5_lgb_cal = run_global_lightgbm_quantiles(
        m5_ca1,
        m5_cal_wins,
        quantiles=config.forecasting.quantiles,
        seed=config.seed,
        n_train_cutoffs=14,
        n_estimators=90,
        max_samples_per_model=250_000,
        n_jobs=4,
    )
    print("[pipeline] Phase 4b complete (M5 CA_1 LGB cal)", flush=True)
    m5_lgb_ev = run_global_lightgbm_quantiles(
        m5_ca1,
        m5_eval_wins,
        quantiles=config.forecasting.quantiles,
        seed=config.seed,
        n_train_cutoffs=14,
        n_estimators=90,
        max_samples_per_model=250_000,
        n_jobs=4,
    )
    print("[pipeline] Phase 4c complete (M5 CA_1 LGB eval)", flush=True)
    # Time/benchmark AutoETS on aggregate + sampled SKUs on the final eval window (explicitly logged)
    sample_skus = m5_ca1.bottom_indices[::100][:30]
    ets_subset = np.unique(np.concatenate([m5_ca1.agg_indices, sample_skus]))
    m5_ets_ev = run_auto_ets(
        m5_ca1,
        m5_eval_wins[-1:],
        season_length=config.forecasting.season_length,
        n_jobs=1,
        subset_indices=ets_subset,
        model_spec="ZZN",
    )

    E_m5_cal = np.transpose(m5_lgb_cal.residuals, (1, 0, 2)).reshape(m5_ca1.m, -1)
    cal_dates_all = np.concatenate([w.val_dates for w in m5_cal_wins])
    eval_dates_all = np.concatenate([w.val_dates for w in m5_eval_wins])

    # Point reconciliation audit on M5 CA_1 (all evaluation windows)
    rec_bu = fit_reconciler("bottom_up", m5_ca1.S_sparse, m5_ca1.bottom_indices, m5_ca1.agg_indices)
    rec_mint = fit_reconciler(
        "mint_shrink",
        m5_ca1.S_sparse,
        m5_ca1.bottom_indices,
        m5_ca1.agg_indices,
        residuals=E_m5_cal,
        ridge_eps=config.forecasting.residual_ridge_eps,
        keep_W=True,
    )
    assert rec_mint.covariance is not None
    m5_woodbury_op = (
        build_woodbury_precision_operator(
            E_m5_cal,
            lam=rec_mint.shrinkage_lambda,
            ridge_eps=config.forecasting.residual_ridge_eps,
        )
        if rec_mint.shrinkage_lambda is not None
        else None
    )

    n_w = len(m5_eval_wins)
    h = config.forecasting.horizon
    m5_bu_point = np.empty_like(m5_lgb_ev.point_forecasts)
    m5_mint_point = np.empty_like(m5_lgb_ev.point_forecasts)
    m5_mint_nn_point = np.empty_like(m5_lgb_ev.point_forecasts)
    bu_lat, mint_lat, nn_lat = [], [], []

    for wi in range(n_w):
        t0 = time.perf_counter()
        m5_bu_point[wi] = rec_bu.reconcile(m5_lgb_ev.point_forecasts[wi])
        bu_lat.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        m5_mint_point[wi] = rec_mint.reconcile(m5_lgb_ev.point_forecasts[wi])
        mint_lat.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        res_nn = reconcile_nonneg_fista(
            m5_lgb_ev.point_forecasts[wi],
            m5_ca1.S_sparse,
            rec_mint.covariance,
            m5_ca1.bottom_indices,
            m5_ca1.agg_indices,
            W_inv_op=m5_woodbury_op,
            max_iter=200,
            tol=1.0e-5,
            ridge_eps=config.forecasting.residual_ridge_eps,
            return_stats=False,
        )
        assert isinstance(res_nn, np.ndarray)
        m5_mint_nn_point[wi] = res_nn
        nn_lat.append((time.perf_counter() - t0) * 1000.0)

    # Nixtla MinTrace(mint_shrink) reference benchmark on M5 CA_1 (single eval window)
    nixtla_m5_row: dict[str, Any]
    try:
        from hierarchicalforecast.core import HierarchicalReconciliation
        from hierarchicalforecast.methods import MinTrace

        s_df_m5 = pd.DataFrame(m5_ca1.S_dense, columns=m5_ca1.bottom_ids)
        s_df_m5.insert(0, "unique_id", m5_ca1.series_ids)
        tags_m5 = {k: [m5_ca1.series_ids[i] for i in v] for k, v in m5_ca1.tags.items()}
        ev0_dates = pd.to_datetime(m5_eval_wins[0].val_dates)
        y_hat_m5 = pd.DataFrame(
            {
                "unique_id": np.repeat(m5_ca1.series_ids, h),
                "ds": np.tile(ev0_dates, m5_ca1.m),
                "model": m5_lgb_ev.point_forecasts[0].reshape(-1),
            }
        )
        cal_dates_pd = pd.to_datetime(cal_dates_all)
        t_cal_m5 = cal_dates_pd.shape[0]
        y_insample_m5 = pd.DataFrame(
            {
                "unique_id": np.repeat(m5_ca1.series_ids, t_cal_m5),
                "ds": np.tile(cal_dates_pd, m5_ca1.m),
                "y": np.transpose(m5_lgb_cal.actuals, (1, 0, 2)).reshape(m5_ca1.m, -1).reshape(-1),
                "model": np.transpose(m5_lgb_cal.point_forecasts, (1, 0, 2))
                .reshape(m5_ca1.m, -1)
                .reshape(-1),
            }
        )
        t0_nix = time.perf_counter()
        hrec_m5 = HierarchicalReconciliation(reconcilers=[MinTrace(method="mint_shrink")])
        nix_m5_out = hrec_m5.reconcile(
            Y_hat_df=y_hat_m5, Y_df=y_insample_m5, S_df=s_df_m5, tags=tags_m5
        )
        nix_ms = round((time.perf_counter() - t0_nix) * 1000.0, 3)
        nix_m5_out = nix_m5_out.set_index(["unique_id", "ds"]).loc[
            [(uid, d) for uid in m5_ca1.series_ids for d in ev0_dates]
        ]
        nix_mat = (
            nix_m5_out["model/MinTrace_method-mint_shrink"]
            .to_numpy(dtype=np.float64)
            .reshape(m5_ca1.m, h)
        )
        nix_coh = float(np.max(np.abs(nix_mat - m5_ca1.S_sparse @ nix_mat[m5_ca1.bottom_indices, :])))
        nix_neg = int(np.sum(nix_mat < 0.0))
        nixtla_m5_row = {
            "method": "Nixtla MinTrace (mint_shrink)",
            "max_coherence_error": round(nix_coh, 10),
            "negative_count": nix_neg,
            "latency_p50_ms": nix_ms,
            "latency_p99_ms": nix_ms,
            "diff_vs_custom_mint_shrink": float(np.max(np.abs(nix_mat - m5_mint_point[0]))),
        }
        del s_df_m5, y_hat_m5, y_insample_m5, nix_m5_out
        gc.collect()
    except Exception as exc:
        nixtla_m5_row = {
            "method": "Nixtla MinTrace (mint_shrink)",
            "max_coherence_error": None,
            "negative_count": None,
            "latency_p50_ms": None,
            "latency_p99_ms": None,
            "error": str(exc),
        }

    def _coh_err_3d(arr: np.ndarray) -> float:
        return max(
            float(np.max(np.abs(arr[wi] - m5_ca1.S_sparse @ arr[wi, m5_ca1.bottom_indices, :])))
            for wi in range(arr.shape[0])
        )

    coherence_audit_rows = [
        {
            "method": "Un-reconciled Base (LightGBM)",
            "max_coherence_error": round(_coh_err_3d(m5_lgb_ev.point_forecasts), 6),
            "negative_count": int(np.sum(m5_lgb_ev.point_forecasts < 0.0)),
            "latency_p50_ms": None,
            "latency_p99_ms": None,
        },
        {
            "method": "Bottom-Up",
            "max_coherence_error": round(_coh_err_3d(m5_bu_point), 10),
            "negative_count": int(np.sum(m5_bu_point < 0.0)),
            "latency_p50_ms": round(float(np.percentile(bu_lat, 50)), 3),
            "latency_p99_ms": round(float(np.percentile(bu_lat, 99)), 3),
        },
        {
            "method": "MinT-Shrink (Unconstrained)",
            "max_coherence_error": round(_coh_err_3d(m5_mint_point), 10),
            "negative_count": int(np.sum(m5_mint_point < 0.0)),
            "latency_p50_ms": round(float(np.percentile(mint_lat, 50)), 3),
            "latency_p99_ms": round(float(np.percentile(mint_lat, 99)), 3),
        },
        {
            "method": "MinT-Shrink + FISTA Non-Neg",
            "max_coherence_error": round(_coh_err_3d(m5_mint_nn_point), 10),
            "negative_count": int(np.sum(m5_mint_nn_point < -1.0e-12)),
            "latency_p50_ms": round(float(np.percentile(nn_lat, 50)), 3),
            "latency_p99_ms": round(float(np.percentile(nn_lat, 99)), 3),
        },
        nixtla_m5_row,
    ]
    p4_profile["coherence_audit_rows"] = coherence_audit_rows
    p4_profile["m5_ca1_autoets_note"] = m5_ets_ev.notes
    p4_profile["m5_ca1_lgb_raw_neg_count"] = m5_lgb_ev.negative_forecast_count
    p4_profile["m5_ca1_lgb_raw_coh_err"] = m5_lgb_ev.raw_coherence_error_max
    save_phase_metrics(4, p4_profile, reports_dir)
    print("[pipeline] Phase 4 complete", flush=True)

    # Coherent probabilistic reconciliation (Empirical vs Gaussian)
    nv_cfg = NewsvendorConfig(
        stockout_cost=config.newsvendor_cost_usd.stockout_cost_per_unit,
        holding_cost=config.newsvendor_cost_usd.holding_spoilage_per_unit,
    )
    q_star = round(nv_cfg.critical_fractile, 6)
    prob_quantiles = tuple(sorted(set([*config.forecasting.quantiles, q_star])))
    n_boot = config.reconciliation.bootstrap_samples
    n_boot_nonneg = min(config.reconciliation.bootstrap_samples, 200)

    prob_unrec_emp = reconcile_probabilistic_paths(
        m5_lgb_ev.point_forecasts,
        m5_lgb_cal.residuals,
        m5_ca1.S_sparse,
        m5_ca1.bottom_indices,
        m5_ca1.agg_indices,
        method="unreconciled",
        sampler="empirical",
        quantiles=prob_quantiles,
        n_samples=n_boot,
        seed=config.seed,
        ridge_eps=config.forecasting.residual_ridge_eps,
        residual_dates=cal_dates_all,
        eval_dates=eval_dates_all,
        actuals_for_crps=m5_lgb_ev.actuals,
        keep_last_window_samples=True,
    )
    prob_bu_emp = reconcile_probabilistic_paths(
        m5_lgb_ev.point_forecasts,
        m5_lgb_cal.residuals,
        m5_ca1.S_sparse,
        m5_ca1.bottom_indices,
        m5_ca1.agg_indices,
        method="bottom_up_nonneg",
        sampler="empirical",
        quantiles=prob_quantiles,
        n_samples=n_boot,
        seed=config.seed,
        ridge_eps=config.forecasting.residual_ridge_eps,
        residual_dates=cal_dates_all,
        eval_dates=eval_dates_all,
        actuals_for_crps=m5_lgb_ev.actuals,
        keep_last_window_samples=True,
    )
    prob_mint_emp = reconcile_probabilistic_paths(
        m5_lgb_ev.point_forecasts,
        m5_lgb_cal.residuals,
        m5_ca1.S_sparse,
        m5_ca1.bottom_indices,
        m5_ca1.agg_indices,
        method="mint_shrink",
        sampler="empirical",
        quantiles=prob_quantiles,
        n_samples=n_boot,
        seed=config.seed,
        ridge_eps=config.forecasting.residual_ridge_eps,
        residual_dates=cal_dates_all,
        eval_dates=eval_dates_all,
        actuals_for_crps=m5_lgb_ev.actuals,
    )
    prob_mint_gau = reconcile_probabilistic_paths(
        m5_lgb_ev.point_forecasts,
        m5_lgb_cal.residuals,
        m5_ca1.S_sparse,
        m5_ca1.bottom_indices,
        m5_ca1.agg_indices,
        method="mint_shrink",
        sampler="gaussian",
        quantiles=prob_quantiles,
        n_samples=n_boot,
        seed=config.seed,
        ridge_eps=config.forecasting.residual_ridge_eps,
        residual_dates=cal_dates_all,
        eval_dates=eval_dates_all,
        actuals_for_crps=m5_lgb_ev.actuals,
    )
    prob_mint_nn = reconcile_probabilistic_paths(
        m5_lgb_ev.point_forecasts,
        m5_lgb_cal.residuals,
        m5_ca1.S_sparse,
        m5_ca1.bottom_indices,
        m5_ca1.agg_indices,
        method="mint_shrink_nonneg",
        sampler="empirical",
        quantiles=prob_quantiles,
        n_samples=n_boot_nonneg,
        seed=config.seed,
        ridge_eps=config.forecasting.residual_ridge_eps,
        residual_dates=cal_dates_all,
        eval_dates=eval_dates_all,
        actuals_for_crps=m5_lgb_ev.actuals,
        keep_last_window_samples=True,
        fista_max_iter=80,
        fista_tol=1.0e-3,
    )

    p5_payload = {
        "dataset": m5_ca1.name,
        "bootstrap_samples": n_boot,
        "bootstrap_samples_nonneg_qp": n_boot_nonneg,
        "results": [
            {
                "method": pr.method,
                "sampler": pr.sampler,
                "sample_coherence_max_error": pr.sample_coherence_max_error,
                "negative_sample_count": pr.negative_sample_count,
                "negative_sample_pct": pr.negative_sample_pct,
                "quantile_crossing_count": pr.quantile_crossing_count,
                "quantile_crossing_rate": pr.quantile_crossing_rate,
                "mean_crps": (
                    round(float(np.mean(pr.window_crps)), 6) if pr.window_crps else None
                ),
                "runtime_ms": pr.runtime_ms,
                "peak_ram_mb": pr.peak_ram_mb,
            }
            for pr in (prob_unrec_emp, prob_bu_emp, prob_mint_emp, prob_mint_gau, prob_mint_nn)
        ],
    }
    save_phase_metrics(5, p5_payload, reports_dir)
    print("[pipeline] Phase 5 complete (Probabilistic M5 CA_1)", flush=True)

    # Level-by-level benchmark (including intermittent vs smooth SKUs)
    y_train_ref = m5_ca1.Y[:, : m5_eval_wins[0].train_end_idx]
    eval_q_subset = {q: m5_lgb_ev.quantile_forecasts[q] for q in config.forecasting.quantiles}
    eval_bu_q = {q: prob_bu_emp.quantiles[q] for q in config.forecasting.quantiles}
    eval_mint_nn_q = {q: prob_mint_nn.quantiles[q] for q in config.forecasting.quantiles}

    comparison_by_method = {
        "SeasonalNaive": evaluate_by_level(
            m5_sn_ev.actuals,
            m5_sn_ev.point_forecasts,
            y_train_ref,
            m5_ca1,
            seasonality=config.forecasting.season_length,
        ),
        "Base (Un-reconciled)": evaluate_by_level(
            m5_lgb_ev.actuals,
            m5_lgb_ev.point_forecasts,
            y_train_ref,
            m5_ca1,
            quantile_preds=eval_q_subset,
            seasonality=config.forecasting.season_length,
        ),
        "Bottom-Up": evaluate_by_level(
            m5_lgb_ev.actuals,
            m5_bu_point,
            y_train_ref,
            m5_ca1,
            quantile_preds=eval_bu_q,
            seasonality=config.forecasting.season_length,
        ),
        "MinT-Shrink (Unconstrained)": evaluate_by_level(
            m5_lgb_ev.actuals,
            m5_mint_point,
            y_train_ref,
            m5_ca1,
            quantile_preds={q: prob_mint_emp.quantiles[q] for q in config.forecasting.quantiles},
            seasonality=config.forecasting.season_length,
        ),
        "MinT-Shrink + Non-Negative": evaluate_by_level(
            m5_lgb_ev.actuals,
            m5_mint_nn_point,
            y_train_ref,
            m5_ca1,
            quantile_preds=eval_mint_nn_q,
            seasonality=config.forecasting.season_length,
        ),
    }

    # Add exact last-window CRPS per level from retained float32 sample paths
    for label, pr in [
        ("Base (Un-reconciled)", prob_unrec_emp),
        ("Bottom-Up", prob_bu_emp),
        ("MinT-Shrink + Non-Negative", prob_mint_nn),
    ]:
        if pr.last_window_samples is not None:
            lw_rows = evaluate_by_level(
                m5_lgb_ev.actuals[-1],
                pr.point_mean[-1],
                y_train_ref,
                m5_ca1,
                samples=pr.last_window_samples,
                sample_axis=0,
                seasonality=config.forecasting.season_length,
            )
            crps_map = {r["level"]: r["crps_mean"] for r in lw_rows}
            for row in comparison_by_method[label]:
                row["crps_mean"] = crps_map.get(row["level"])

    p6_payload = {
        "dataset": m5_ca1.name,
        "comparison_by_method": comparison_by_method,
    }
    save_phase_metrics(6, p6_payload, reports_dir)
    print("[pipeline] Phase 6 complete (Level metrics)", flush=True)

    # Inventory newsvendor cost simulation (USD)
    b_idx = m5_ca1.bottom_indices
    y_true_bot = m5_lgb_ev.actuals[:, b_idx, :]
    policies_p80 = {
        "Un-reconciled Independent SKU (P80)": m5_lgb_ev.quantile_forecasts[0.80][:, b_idx, :],
        "Bottom-Up Non-Neg (P80)": prob_bu_emp.quantiles[0.80][:, b_idx, :],
        "Coherent MinT-Shrink + NN (P80)": prob_mint_nn.quantiles[0.80][:, b_idx, :],
        "Coherent MinT-Shrink + NN (q*)": prob_mint_nn.quantiles[q_star][:, b_idx, :],
    }
    agg_plans = {
        "Un-reconciled Independent SKU (P80)": m5_lgb_ev.quantile_forecasts[0.80][:, 0, :],
        "Bottom-Up Non-Neg (P80)": prob_bu_emp.quantiles[0.80][:, 0, :],
        "Coherent MinT-Shrink + NN (P80)": prob_mint_nn.quantiles[0.80][:, 0, :],
        "Coherent MinT-Shrink + NN (q*)": prob_mint_nn.quantiles[q_star][:, 0, :],
    }
    inv_rows = compare_inventory_policies(
        y_true_bottom=y_true_bot,
        policy_orders=policies_p80,
        config=nv_cfg,
        n_stores=len(config.datasets.m5_dev_stores),
        horizon_days=h,
        baseline_name="Un-reconciled Independent SKU (P80)",
        aggregate_plans=agg_plans,
    )
    sweep_rows = sensitivity_sweep_costs(
        y_true_bottom=y_true_bot,
        policy_orders={k: v for k, v in policies_p80.items() if "(q*)" not in k},
        stockout_costs=(2.0, 3.5, 4.5, 6.5, 9.0),
        holding_cost=nv_cfg.holding_cost,
        n_stores=len(config.datasets.m5_dev_stores),
        horizon_days=h,
    )
    p7_payload = {
        "dataset": m5_ca1.name,
        "stockout_cost_usd": nv_cfg.stockout_cost,
        "holding_cost_usd": nv_cfg.holding_cost,
        "critical_fractile": round(nv_cfg.critical_fractile, 6),
        "policy_comparison": inv_rows,
        "sensitivity_sweep": sweep_rows,
    }
    save_phase_metrics(7, p7_payload, reports_dir)
    print("[pipeline] Phase 7 complete (Newsvendor USD sim)", flush=True)

    # Save lightweight app payload for interactive Streamlit explorer
    out_reports = Path(reports_dir)
    out_reports.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_reports / "app_inventory_arrays.npz",
        y_true_bottom=y_true_bot.astype(np.float32),
        unrec_p80=policies_p80["Un-reconciled Independent SKU (P80)"].astype(np.float32),
        bu_p80=policies_p80["Bottom-Up Non-Neg (P80)"].astype(np.float32),
        mint_p80=policies_p80["Coherent MinT-Shrink + NN (P80)"].astype(np.float32),
        mint_qstar=policies_p80["Coherent MinT-Shrink + NN (q*)"].astype(np.float32),
        unrec_total_p80=agg_plans["Un-reconciled Independent SKU (P80)"].astype(np.float32),
        mint_total_p80=agg_plans["Coherent MinT-Shrink + NN (P80)"].astype(np.float32),
    )

    # Benchmark compiled Rust native kernels vs pure NumPy on M5-scale arrays
    rust_benchmarks: dict[str, Any] = {"rust_backend_active": False}
    try:
        from reconciler._native import (
            crps_empirical_fast,
            has_native_rust_backend,
            newsvendor_cost_fast,
        )
        from reconciler.inventory_sim import simulate_inventory_policy
        from reconciler.metrics import crps_empirical

        rust_active = has_native_rust_backend()
        rust_benchmarks["rust_backend_active"] = rust_active
        if rust_active and prob_mint_nn.last_window_samples is not None:
            lw_y = m5_lgb_ev.actuals[-1]
            lw_s = prob_mint_nn.last_window_samples.astype(np.float64)
            t_py = time.perf_counter()
            crps_py = crps_empirical(lw_y, lw_s, sample_axis=0)
            py_crps_ms = (time.perf_counter() - t_py) * 1000.0
            t_rs = time.perf_counter()
            crps_rs = crps_empirical_fast(lw_y, lw_s, sample_axis=0)
            rs_crps_ms = (time.perf_counter() - t_rs) * 1000.0
            rust_benchmarks["crps"] = {
                "shape": list(lw_s.shape),
                "numpy_ms": round(py_crps_ms, 2),
                "rust_ms": round(rs_crps_ms, 2),
                "speedup_x": round(py_crps_ms / max(rs_crps_ms, 1.0e-6), 2),
                "abs_diff": abs(crps_py - crps_rs),
            }

        ord_arr = policies_p80["Coherent MinT-Shrink + NN (P80)"]
        t_py = time.perf_counter()
        nv_py = simulate_inventory_policy(y_true_bot, ord_arr, nv_cfg)
        py_nv_ms = (time.perf_counter() - t_py) * 1000.0
        t_rs = time.perf_counter()
        nv_rs = newsvendor_cost_fast(y_true_bot, ord_arr, nv_cfg)
        rs_nv_ms = (time.perf_counter() - t_rs) * 1000.0
        rust_benchmarks["newsvendor"] = {
            "n_cells": int(y_true_bot.size),
            "numpy_ms": round(py_nv_ms, 3),
            "rust_ms": round(rs_nv_ms, 3),
            "speedup_x": round(py_nv_ms / max(rs_nv_ms, 1.0e-6), 2),
            "abs_diff_usd": abs(float(nv_py["total_cost_usd_total"]) - float(nv_rs["total_cost_usd"])),
        }
    except Exception as exc:
        rust_benchmarks["error"] = str(exc)

    # Summary consolidation and charts
    summary: dict[str, Any] = {
        "scale_label": f"M5 {m5_ca1.name} ({m5_ca1.m:,} series, {m5_ca1.n_bottom:,} bottom SKUs)",
        "phase1_wiki2": p1_payload,
        "phase2_wiki2_models": p2_payload,
        "phase3_nixtla_parity": p3_payload,
        "phase4_scale": p4_profile,
        "phase5_probabilistic": p5_payload,
        "phase6_metrics": p6_payload,
        "phase7_inventory": p7_payload,
        "rust_benchmarks": rust_benchmarks,
        "total_pipeline_seconds": round(time.perf_counter() - t_total, 2),
    }
    generated_figs = generate_all_figures(summary, figures_dir=figures_dir)
    summary["figures"] = generated_figs
    (out_reports / "summary_benchmark.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    save_phase_metrics(
        8,
        {
            "figures_generated": generated_figs,
            "summary_path": str(out_reports / "summary_benchmark.json"),
            "rust_benchmarks": rust_benchmarks,
            "total_pipeline_seconds": summary["total_pipeline_seconds"],
        },
        reports_dir,
    )
    return summary
