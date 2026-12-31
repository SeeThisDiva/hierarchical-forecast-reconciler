"""Phase 7: Asymmetric newsvendor inventory cost simulation in USD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from reconciler.exceptions import ConfigurationError


@dataclass(frozen=True)
class NewsvendorConfig:
    stockout_cost: float = 4.50
    holding_cost: float = 1.00
    round_orders: bool = False
    clip_negative_orders: bool = True

    def __post_init__(self) -> None:
        if self.stockout_cost < 0.0:
            raise ConfigurationError(f"stockout_cost must be non-negative, got {self.stockout_cost}.")
        if self.holding_cost < 0.0:
            raise ConfigurationError(f"holding_cost must be non-negative, got {self.holding_cost}.")
        if self.stockout_cost + self.holding_cost <= 0.0:
            raise ConfigurationError("stockout_cost + holding_cost must be strictly positive.")

    @property
    def critical_fractile(self) -> float:
        """Optimal newsvendor quantile q* = c_u / (c_u + c_o)."""
        return self.stockout_cost / (self.stockout_cost + self.holding_cost)


def simulate_inventory_policy(
    y_true_bottom: np.ndarray,
    order_qty_bottom: np.ndarray,
    config: NewsvendorConfig,
    n_stores: int = 1,
    horizon_days: int = 7,
    aggregate_plan_total: np.ndarray | None = None,
) -> dict[str, Any]:
    """Simulate asymmetric newsvendor cost on realized bottom-SKU demand.

    Inputs accept shape ``(n_bottom, T)`` or ``(n_windows, n_bottom, h)``.
    Reports weekly USD cost normalized per store.
    """
    if n_stores <= 0:
        raise ConfigurationError(f"n_stores must be positive, got {n_stores}.")
    if horizon_days <= 0:
        raise ConfigurationError(f"horizon_days must be positive, got {horizon_days}.")

    yt = np.asarray(y_true_bottom, dtype=np.float64)
    qo = np.asarray(order_qty_bottom, dtype=np.float64)
    if yt.shape != qo.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs order_qty {qo.shape}.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(qo))):
        raise ValueError("y_true_bottom and order_qty_bottom must be finite.")

    raw_negative_orders = int(np.sum(qo < 0.0))
    effective_orders = np.maximum(0.0, qo) if config.clip_negative_orders else qo.copy()
    if config.round_orders:
        effective_orders = np.rint(effective_orders)

    stockout_units = np.maximum(0.0, yt - effective_orders)
    overstock_units = np.maximum(0.0, effective_orders - yt)

    stockout_sum = float(np.sum(stockout_units))
    overstock_sum = float(np.sum(overstock_units))
    stockout_cost_total = stockout_sum * config.stockout_cost
    holding_cost_total = overstock_sum * config.holding_cost
    total_cost_usd = stockout_cost_total + holding_cost_total

    n_days = int(yt.shape[0] * yt.shape[2]) if yt.ndim == 3 else int(yt.shape[-1])
    n_weeks = float(n_days) / float(horizon_days)
    norm_factor = float(n_stores) * max(n_weeks, 1.0e-12)

    demand_total = float(np.sum(np.maximum(0.0, yt)))
    unmet_total = stockout_sum
    fill_rate = 1.0 - (unmet_total / demand_total) if demand_total > 0.0 else 1.0
    service_level = float(np.mean(stockout_units <= 1.0e-9))

    coherence_gap_total: float | None = None
    if aggregate_plan_total is not None:
        agg = np.asarray(aggregate_plan_total, dtype=np.float64)
        summed = np.sum(qo, axis=1) if qo.ndim == 3 else np.sum(qo, axis=0)
        coherence_gap_total = float(np.max(np.abs(agg - summed)))

    return {
        "stockout_units_total": stockout_sum,
        "overstock_units_total": overstock_sum,
        "stockout_units_weekly_per_store": round(stockout_sum / norm_factor, 2),
        "overstock_units_weekly_per_store": round(overstock_sum / norm_factor, 2),
        "stockout_cost_usd_weekly_per_store": round(stockout_cost_total / norm_factor, 2),
        "holding_cost_usd_weekly_per_store": round(holding_cost_total / norm_factor, 2),
        "total_cost_usd_total": total_cost_usd,
        "total_cost_usd_weekly_per_store": round(total_cost_usd / norm_factor, 2),
        "fill_rate_pct": round(fill_rate * 100.0, 2),
        "service_level_pct": round(service_level * 100.0, 2),
        "raw_negative_order_count": raw_negative_orders,
        "coherence_gap_total": (
            round(coherence_gap_total, 6) if coherence_gap_total is not None else None
        ),
    }


def compare_inventory_policies(
    y_true_bottom: np.ndarray,
    policy_orders: dict[str, np.ndarray],
    config: NewsvendorConfig,
    n_stores: int = 1,
    horizon_days: int = 7,
    baseline_name: str | None = None,
    aggregate_plans: dict[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Compare multiple ordering policies against a baseline in weekly USD per store."""
    if not policy_orders:
        raise ValueError("policy_orders must be non-empty.")

    base_key = baseline_name if baseline_name in policy_orders else next(iter(policy_orders.keys()))
    raw_results: dict[str, dict[str, Any]] = {}
    for name, orders in policy_orders.items():
        agg_plan = aggregate_plans.get(name) if aggregate_plans else None
        raw_results[name] = simulate_inventory_policy(
            y_true_bottom=y_true_bottom,
            order_qty_bottom=orders,
            config=config,
            n_stores=n_stores,
            horizon_days=horizon_days,
            aggregate_plan_total=agg_plan,
        )

    baseline_cost = float(raw_results[base_key]["total_cost_usd_weekly_per_store"])
    rows: list[dict[str, Any]] = []
    for name, res in raw_results.items():
        cost = float(res["total_cost_usd_weekly_per_store"])
        delta_usd = cost - baseline_cost
        delta_pct = (delta_usd / baseline_cost * 100.0) if baseline_cost > 0.0 else 0.0
        rows.append(
            {
                "policy": name,
                **res,
                "delta_usd_weekly_per_store": round(delta_usd, 2),
                "delta_pct_vs_baseline": round(delta_pct, 2),
            }
        )
    return rows


def sensitivity_sweep_costs(
    y_true_bottom: np.ndarray,
    policy_orders: dict[str, np.ndarray],
    stockout_costs: tuple[float, ...] = (2.0, 3.5, 4.5, 6.5, 9.0),
    holding_cost: float = 1.00,
    n_stores: int = 1,
    horizon_days: int = 7,
) -> list[dict[str, Any]]:
    """Sweep stockout-to-holding cost ratios across ordering policies."""
    out: list[dict[str, Any]] = []
    for cu in stockout_costs:
        cfg = NewsvendorConfig(stockout_cost=cu, holding_cost=holding_cost)
        for name, orders in policy_orders.items():
            res = simulate_inventory_policy(
                y_true_bottom, orders, cfg, n_stores=n_stores, horizon_days=horizon_days
            )
            out.append(
                {
                    "stockout_cost_usd": cu,
                    "holding_cost_usd": holding_cost,
                    "cost_ratio": round(cu / holding_cost, 2) if holding_cost > 0 else float("inf"),
                    "critical_fractile": round(cfg.critical_fractile, 4),
                    "policy": name,
                    "weekly_cost_usd_per_store": res["total_cost_usd_weekly_per_store"],
                }
            )
    return out
