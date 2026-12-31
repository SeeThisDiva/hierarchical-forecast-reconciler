"""Phase 6 & 7 unit tests for metrics (including O(B log B) CRPS parity) and newsvendor simulation."""

from __future__ import annotations

import numpy as np
import pytest

from reconciler.exceptions import ConfigurationError
from reconciler.inventory_sim import (
    NewsvendorConfig,
    compare_inventory_policies,
    sensitivity_sweep_costs,
    simulate_inventory_policy,
)
from reconciler.metrics import (
    crps_empirical,
    empirical_coverage,
    mase,
    pinball_loss,
    quantile_crossing_rate,
    rmse,
)


def _crps_brute_force(y_true: np.ndarray, samples: np.ndarray) -> float:
    # samples shape (B, N)
    b = samples.shape[0]
    yt = y_true.reshape(-1)
    xs = samples.reshape(b, -1)
    vals = []
    for j in range(yt.size):
        col = xs[:, j]
        t1 = np.mean(np.abs(col - yt[j]))
        t2 = 0.5 * np.mean(np.abs(col[:, None] - col[None, :]))
        vals.append(t1 - t2)
    return float(np.mean(vals))


def test_crps_fast_matches_brute_force_exact() -> None:
    rng = np.random.default_rng(7)
    y = rng.normal(10.0, 3.0, size=(6, 4))
    samples = rng.normal(9.5, 3.5, size=(80, 6, 4))
    fast = crps_empirical(y, samples, sample_axis=0)
    brute = _crps_brute_force(y, samples.reshape(80, -1))
    assert abs(fast - brute) < 1.0e-12
    assert fast >= 0.0


def test_pinball_loss_analytical_identities() -> None:
    y = np.array([10.0, 10.0, 10.0])
    assert pinball_loss(y, y, 0.8) == 0.0
    # Under-predict by 2 at q=0.8 => 0.8 * 2 = 1.6
    assert np.isclose(pinball_loss(y, y - 2.0, 0.8), 1.6)
    # Over-predict by 2 at q=0.8 => 0.2 * 2 = 0.4
    assert np.isclose(pinball_loss(y, y + 2.0, 0.8), 0.4)
    # q=0.5 equals 0.5 * MAE
    assert np.isclose(pinball_loss(y, y + 2.0, 0.5), 1.0)


def test_mase_handles_zero_scale_constant_series_cleanly() -> None:
    y_train = np.array(
        [
            [0.0] * 21,  # constant zero-scale series
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0] * 3,  # seasonal period 7 -> scale 0
            [1.0, 3.0, 2.0, 5.0, 4.0, 2.0, 1.0, 2.0, 5.0, 1.0, 7.0, 6.0, 4.0, 2.0, 3.0, 4.0, 2.0, 6.0, 5.0, 3.0, 4.0],
        ]
    )
    y_true = np.ones((3, 4))
    y_pred = np.zeros((3, 4))
    res = mase(y_true, y_pred, y_train, seasonality=7)
    assert res["zero_scale_series_count"] == 2
    assert res["valid_series_count"] == 1
    assert res["mase_mean"] is not None and np.isfinite(res["mase_mean"])


def test_rmse_coverage_and_crossing_rate() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.isclose(rmse(y, y + 3.0), 3.0)
    assert np.isclose(empirical_coverage(y, np.array([1.0, 1.0, 4.0, 3.0]), np.array([2.0, 2.0, 5.0, 4.0])), 0.75)
    q_preds = {0.1: np.array([1.0, 5.0]), 0.5: np.array([2.0, 4.0]), 0.9: np.array([3.0, 6.0])}
    # 2 adjacent pairs * 2 entries = 4 pairs; 1 violation (0.1=5.0 > 0.5=4.0)
    assert np.isclose(quantile_crossing_rate(q_preds), 0.25)


def test_newsvendor_critical_fractile_optimality() -> None:
    rng = np.random.default_rng(42)
    cu, co = 45.0, 10.0
    cfg = NewsvendorConfig(stockout_cost=cu, holding_cost=co)
    assert np.isclose(cfg.critical_fractile, 45.0 / 55.0)

    demand = rng.normal(100.0, 20.0, size=(1, 20000)).clip(min=0.0)
    q_star = float(np.quantile(demand, cfg.critical_fractile))
    costs = {}
    for label, qty in [("q_low", q_star - 15.0), ("q_star", q_star), ("q_high", q_star + 15.0)]:
        costs[label] = simulate_inventory_policy(
            demand, np.full_like(demand, qty), cfg, n_stores=1, horizon_days=7
        )["total_cost_usd_weekly_per_store"]
    assert costs["q_star"] < costs["q_low"]
    assert costs["q_star"] < costs["q_high"]


def test_newsvendor_exact_usd_arithmetic_and_validation() -> None:
    cfg = NewsvendorConfig(stockout_cost=4.50, holding_cost=1.00)
    y_true = np.array([[10.0, 5.0, 0.0, 8.0, 7.0, 6.0, 4.0]])
    orders = np.array([[8.0, 7.0, 2.0, 8.0, 10.0, 5.0, 4.0]])
    # stockout = 2 + 0 + 0 + 0 + 0 + 1 + 0 = 3 => 3 * 45 = 135
    # overstock = 0 + 2 + 2 + 0 + 3 + 0 + 0 = 7 => 7 * 10 = 70
    # total = 20.50 USD for 1 store, 1 week
    res = simulate_inventory_policy(y_true, orders, cfg, n_stores=1, horizon_days=7)
    assert res["stockout_units_total"] == 3.0
    assert res["overstock_units_total"] == 7.0
    assert res["total_cost_usd_weekly_per_store"] == 20.5

    rows = compare_inventory_policies(y_true, {"base": orders, "exact": y_true}, cfg)
    assert rows[1]["total_cost_usd_weekly_per_store"] == 0.0
    assert rows[1]["delta_pct_vs_baseline"] == -100.0

    sweep = sensitivity_sweep_costs(y_true, {"base": orders}, stockout_costs=(2.0, 4.5))
    assert len(sweep) == 2

    with pytest.raises(ConfigurationError):
        NewsvendorConfig(stockout_cost=-1.0, holding_cost=10.0)
