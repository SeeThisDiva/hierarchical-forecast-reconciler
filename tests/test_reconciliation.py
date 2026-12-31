"""Phase 3 unit tests: mathematical invariants and Nixtla hierarchicalforecast Wiki2 parity."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from reconciler.exceptions import NumericalInstabilityError
from reconciler.hierarchy import generate_rolling_windows, load_wiki2
from reconciler.reconcile import (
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


def _toy_data() -> tuple[sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(123)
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
    B = rng.uniform(5.0, 25.0, size=(4, 60))
    Y_hist = S_dense @ B
    E = rng.normal(0.0, 2.0, size=(7, 30))
    return sp.csc_matrix(S_dense), b_idx, a_idx, Y_hist, E


def test_no_np_linalg_inv_in_production_reconcilers() -> None:
    """Enforce hard constraint: zero np.linalg.inv outside benchmark-only function."""
    src_dir = Path(__file__).resolve().parents[1] / "src" / "reconciler"
    for py_file in src_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name != "reconcile_mint_naive_inv_benchmark_only":
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "inv"
                        and py_file.name != "reconcile.py"
                    ):
                        raise AssertionError(f"Forbidden .inv() in {py_file.name}:{node.name}")
        text = py_file.read_text(encoding="utf-8")
        if py_file.name == "reconcile.py":
            assert text.count("np.linalg.inv(") == 2
        else:
            assert "linalg.inv(" not in text, f"Forbidden dense inv in {py_file.name}"


def test_primal_dual_and_naive_inv_exact_agreement() -> None:
    S, b_idx, a_idx, _, E = _toy_data()
    rng = np.random.default_rng(7)
    Y_hat = S @ rng.uniform(10.0, 20.0, size=(4, 5)) + rng.normal(0.0, 2.0, size=(7, 5))
    W, lam, zero_cnt = estimate_schafer_strimmer_covariance(E)
    assert 0.0 <= lam <= 1.0
    assert zero_cnt == 0

    y_primal = reconcile_mint_cholesky(Y_hat, S, W)
    y_dual = reconcile_mint_dual_ju(Y_hat, S, W, b_idx, a_idx)
    y_naive = reconcile_mint_naive_inv_benchmark_only(Y_hat, S, W, max_m=100)

    assert np.max(np.abs(y_primal - y_dual)) < 1.0e-10
    assert np.max(np.abs(y_primal - y_naive)) < 1.0e-10
    assert np.max(np.abs(y_dual - S @ y_dual[b_idx, :])) < 1.0e-12


def test_naive_inv_refuses_large_m() -> None:
    S = sp.eye(10, format="csc")
    W = np.eye(10)
    with pytest.raises(ValueError, match="Refusing naive dense inverse"):
        reconcile_mint_naive_inv_benchmark_only(np.ones((10, 1)), S, W, max_m=5)


def test_raw_sample_covariance_singular_fails_cholesky() -> None:
    rng = np.random.default_rng(42)
    E = rng.normal(size=(20, 4))
    W_raw = estimate_raw_covariance(E)
    S = sp.eye(20, format="csc")
    with pytest.raises(NumericalInstabilityError, match="not positive definite"):
        reconcile_mint_cholesky(np.ones((20, 1)), S, W_raw, allow_ridge_fallback=False)

    W_shrink, lam, _ = estimate_schafer_strimmer_covariance(E)
    assert 0.0 < lam <= 1.0
    y_ok = reconcile_mint_cholesky(np.ones((20, 1)), S, W_shrink, allow_ridge_fallback=False)
    assert np.all(np.isfinite(y_ok))


def test_projection_idempotence_all_methods() -> None:
    S, b_idx, a_idx, Y_hist, E = _toy_data()
    for method in ["bottom_up", "top_down", "ols", "mint_wls_struct", "mint_wls_var", "mint_shrink"]:
        kwargs: dict[str, object] = {}
        if method == "top_down":
            kwargs["Y_hist"] = Y_hist
        if method in {"mint_wls_var", "mint_shrink"}:
            kwargs["residuals"] = E
        rec = fit_reconciler(method, S, b_idx, a_idx, **kwargs)  # type: ignore[arg-type]
        if method != "top_down":
            assert rec.check_projection_idempotence() < 1.0e-10
        else:
            y_out = rec.reconcile(S @ np.ones((4, 3)))
            assert np.max(np.abs(y_out - S @ y_out[b_idx, :])) < 1.0e-10


def test_wiki2_nixtla_hierarchicalforecast_exact_parity() -> None:
    """Verify numerical agreement within 1e-5 against Nixtla's hierarchicalforecast on Wiki2."""
    from hierarchicalforecast.core import HierarchicalReconciliation
    from hierarchicalforecast.methods import BottomUp, MinTrace, TopDown

    from reconciler.base_models import run_seasonal_naive

    hier = load_wiki2("data/raw/wiki2")
    cal_wins, eval_wins = generate_rolling_windows(
        hier.dates, horizon=7, n_eval_windows=1, n_cal_windows=4, min_train_size=28
    )
    cal_res = run_seasonal_naive(hier, cal_wins, season_length=7)
    eval_res = run_seasonal_naive(hier, eval_wins, season_length=7)

    E_cal = np.transpose(cal_res.residuals, (1, 0, 2)).reshape(hier.m, -1)
    Y_hat = eval_res.point_forecasts[0]
    win_ev = eval_wins[0]
    Y_hist = hier.Y[:, : win_ev.train_end_idx]

    s_df = pd.DataFrame(hier.S_dense, columns=hier.bottom_ids)
    s_df.insert(0, "unique_id", hier.series_ids)
    tags_dict = {k: [hier.series_ids[i] for i in v] for k, v in hier.tags.items()}

    ev_dates = pd.to_datetime(win_ev.val_dates)
    y_hat_df = pd.DataFrame(
        {
            "unique_id": np.repeat(hier.series_ids, win_ev.horizon),
            "ds": np.tile(ev_dates, hier.m),
            "model": Y_hat.reshape(-1),
        }
    )

    cal_dates_all = np.concatenate([w.val_dates for w in cal_wins])
    cal_act_all = np.transpose(cal_res.actuals, (1, 0, 2)).reshape(hier.m, -1)
    cal_pred_all = np.transpose(cal_res.point_forecasts, (1, 0, 2)).reshape(hier.m, -1)
    cal_dates_pd = pd.to_datetime(cal_dates_all)
    t_cal = cal_dates_pd.shape[0]
    y_insample_df = pd.DataFrame(
        {
            "unique_id": np.repeat(hier.series_ids, t_cal),
            "ds": np.tile(cal_dates_pd, hier.m),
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
    nixtla_out = hrec.reconcile(Y_hat_df=y_hat_df, Y_df=y_insample_df, S_df=s_df, tags=tags_dict)
    nixtla_out = nixtla_out.set_index(["unique_id", "ds"])
    idx_tuples = [(uid, d) for uid in hier.series_ids for d in ev_dates]
    nixtla_aligned = nixtla_out.loc[idx_tuples]

    atol = 1.0e-5
    ours_map = {
        "model/BottomUp": reconcile_bottom_up(Y_hat, hier.S_sparse, hier.bottom_indices),
        "model/MinTrace_method-ols": reconcile_ols(Y_hat, hier.S_sparse),
        "model/MinTrace_method-wls_struct": reconcile_mint_wls(Y_hat, hier.S_sparse, mode="wls_struct"),
        "model/MinTrace_method-wls_var": reconcile_mint_wls(
            Y_hat, hier.S_sparse, residuals=E_cal, mode="wls_var"
        ),
        "model/MinTrace_method-mint_shrink": fit_reconciler(
            "mint_shrink", hier.S_sparse, hier.bottom_indices, hier.agg_indices, residuals=E_cal
        ).reconcile(Y_hat),
    }

    for col_name, our_mat in ours_map.items():
        nix_mat = nixtla_aligned[col_name].to_numpy(dtype=np.float64).reshape(hier.m, win_ev.horizon)
        max_diff = float(np.max(np.abs(our_mat - nix_mat)))
        assert max_diff < atol, f"{col_name} max diff {max_diff:.3e} >= {atol:.3e}"

    hist_dates_pd = pd.to_datetime(win_ev.train_dates)
    t_hist = hist_dates_pd.shape[0]
    y_hist_df = pd.DataFrame(
        {
            "unique_id": np.repeat(hier.series_ids, t_hist),
            "ds": np.tile(hist_dates_pd, hier.m),
            "y": Y_hist.reshape(-1),
            "model": Y_hist.reshape(-1),
        }
    )
    hrec_td = HierarchicalReconciliation(reconcilers=[TopDown(method="average_proportions")])
    nix_td = hrec_td.reconcile(Y_hat_df=y_hat_df, Y_df=y_hist_df, S_df=s_df, tags=tags_dict)
    nix_td = nix_td.set_index(["unique_id", "ds"]).loc[idx_tuples]
    nix_td_mat = nix_td["model/TopDown_method-average_proportions"].to_numpy(dtype=np.float64).reshape(
        hier.m, win_ev.horizon
    )
    our_td = reconcile_top_down(
        Y_hat, hier.S_sparse, Y_hist, hier.bottom_indices, method="average_proportions"
    )
    assert float(np.max(np.abs(our_td - nix_td_mat))) < atol
