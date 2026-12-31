"""Typed, validated configuration loader and deterministic seeding utilities."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from reconciler.exceptions import ConfigurationError


@dataclass(frozen=True)
class DatasetsConfig:
    wiki2_dir: str = "data/raw/wiki2"
    m5_raw_dir: str = "data/raw/m5"
    m5_processed_dir: str = "data/processed/m5"
    m5_dev_stores: tuple[str, ...] = ("CA_1",)
    m5_scale_stores: tuple[str, ...] = ("CA_1", "CA_2")


@dataclass(frozen=True)
class ForecastingConfig:
    horizon: int = 7
    rolling_windows: int = 6
    calibration_windows: int = 6
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.80, 0.90)
    residual_ridge_eps: float = 1.0e-6
    season_length: int = 7
    m5_history_days: int = 730


@dataclass(frozen=True)
class ReconciliationConfig:
    methods: tuple[str, ...] = ("bottom_up", "top_down", "ols", "mint_wls", "mint_shrink")
    nnls_enabled: bool = True
    bootstrap_samples: int = 500
    fista_max_iter: int = 500
    fista_tol: float = 1.0e-6


@dataclass(frozen=True)
class VerificationConfig:
    nixtla_atol: float = 1.0e-5
    coherence_atol: float = 1.0e-6


@dataclass(frozen=True)
class NewsvendorCostConfig:
    stockout_cost_per_unit: float = 4.50
    holding_spoilage_per_unit: float = 1.00

    @property
    def critical_fractile(self) -> float:
        total = self.stockout_cost_per_unit + self.holding_spoilage_per_unit
        if total <= 0.0:
            raise ConfigurationError("Sum of stockout and holding costs must be positive.")
        return self.stockout_cost_per_unit / total


@dataclass(frozen=True)
class ProfilingConfig:
    max_ram_gb: float = 6.0
    dense_inv_max_m: int = 1500


@dataclass(frozen=True)
class AppConfig:
    seed: int = 42
    datasets: DatasetsConfig = field(default_factory=DatasetsConfig)
    forecasting: ForecastingConfig = field(default_factory=ForecastingConfig)
    reconciliation: ReconciliationConfig = field(default_factory=ReconciliationConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    newsvendor_cost_usd: NewsvendorCostConfig = field(default_factory=NewsvendorCostConfig)
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)


def _validate_config(cfg: AppConfig) -> None:
    if cfg.seed < 0:
        raise ConfigurationError(f"seed must be non-negative, got {cfg.seed}.")
    if cfg.forecasting.horizon <= 0:
        raise ConfigurationError(
            f"forecasting.horizon must be positive, got {cfg.forecasting.horizon}."
        )
    if cfg.forecasting.rolling_windows <= 0:
        raise ConfigurationError(
            f"forecasting.rolling_windows must be positive, got {cfg.forecasting.rolling_windows}."
        )
    if cfg.forecasting.calibration_windows <= 0:
        raise ConfigurationError(
            "forecasting.calibration_windows must be positive, "
            f"got {cfg.forecasting.calibration_windows}."
        )
    if not cfg.forecasting.quantiles:
        raise ConfigurationError("forecasting.quantiles must not be empty.")
    for q in cfg.forecasting.quantiles:
        if not (0.0 < q < 1.0):
            raise ConfigurationError(f"Each quantile must lie in (0, 1), got {q}.")
    if list(cfg.forecasting.quantiles) != sorted(cfg.forecasting.quantiles):
        raise ConfigurationError("forecasting.quantiles must be sorted ascending.")
    if cfg.forecasting.residual_ridge_eps <= 0.0:
        raise ConfigurationError("forecasting.residual_ridge_eps must be positive.")
    if cfg.forecasting.season_length <= 0:
        raise ConfigurationError("forecasting.season_length must be positive.")
    if cfg.reconciliation.bootstrap_samples <= 0:
        raise ConfigurationError("reconciliation.bootstrap_samples must be positive.")
    if cfg.reconciliation.fista_max_iter <= 0:
        raise ConfigurationError("reconciliation.fista_max_iter must be positive.")
    if cfg.reconciliation.fista_tol <= 0.0:
        raise ConfigurationError("reconciliation.fista_tol must be positive.")
    if cfg.verification.nixtla_atol <= 0.0:
        raise ConfigurationError("verification.nixtla_atol must be positive.")
    if cfg.verification.coherence_atol <= 0.0:
        raise ConfigurationError("verification.coherence_atol must be positive.")
    if cfg.newsvendor_cost_usd.stockout_cost_per_unit < 0.0:
        raise ConfigurationError("stockout_cost_per_unit must be non-negative.")
    if cfg.newsvendor_cost_usd.holding_spoilage_per_unit < 0.0:
        raise ConfigurationError("holding_spoilage_per_unit must be non-negative.")
    if (
        cfg.newsvendor_cost_usd.stockout_cost_per_unit
        + cfg.newsvendor_cost_usd.holding_spoilage_per_unit
        <= 0.0
    ):
        raise ConfigurationError("At least one newsvendor cost must be strictly positive.")
    if cfg.profiling.max_ram_gb <= 0.0:
        raise ConfigurationError("profiling.max_ram_gb must be positive.")
    if cfg.profiling.dense_inv_max_m <= 0:
        raise ConfigurationError("profiling.dense_inv_max_m must be positive.")
    if not cfg.datasets.m5_dev_stores:
        raise ConfigurationError("datasets.m5_dev_stores must not be empty.")
    if not cfg.datasets.m5_scale_stores:
        raise ConfigurationError("datasets.m5_scale_stores must not be empty.")


def _require_mapping(raw: Any, section: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Config section '{section}' must be a mapping.")
    return raw


def load_config(path: str | Path = "configs/config.yaml") -> AppConfig:
    """Load and validate YAML configuration into a frozen AppConfig dataclass."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise ConfigurationError(f"Configuration file not found: {cfg_path}")

    try:
        raw_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {cfg_path}: {exc}") from exc

    if raw_data is None:
        raise ConfigurationError(f"Configuration file is empty: {cfg_path}")
    if not isinstance(raw_data, dict):
        raise ConfigurationError(f"Top-level config in {cfg_path} must be a mapping.")

    ds = _require_mapping(raw_data.get("datasets"), "datasets")
    fc = _require_mapping(raw_data.get("forecasting"), "forecasting")
    rc = _require_mapping(raw_data.get("reconciliation"), "reconciliation")
    vf = _require_mapping(raw_data.get("verification"), "verification")
    nv = _require_mapping(raw_data.get("newsvendor_cost_usd"), "newsvendor_cost_usd")
    pf = _require_mapping(raw_data.get("profiling"), "profiling")

    try:
        cfg = AppConfig(
            seed=int(raw_data.get("seed", 42)),
            datasets=DatasetsConfig(
                wiki2_dir=str(ds.get("wiki2_dir", "data/raw/wiki2")),
                m5_raw_dir=str(ds.get("m5_raw_dir", "data/raw/m5")),
                m5_processed_dir=str(ds.get("m5_processed_dir", "data/processed/m5")),
                m5_dev_stores=tuple(str(s) for s in ds.get("m5_dev_stores", ["CA_1"])),
                m5_scale_stores=tuple(str(s) for s in ds.get("m5_scale_stores", ["CA_1", "CA_2"])),
            ),
            forecasting=ForecastingConfig(
                horizon=int(fc.get("horizon", 7)),
                rolling_windows=int(fc.get("rolling_windows", 6)),
                calibration_windows=int(fc.get("calibration_windows", 6)),
                quantiles=tuple(float(q) for q in fc.get("quantiles", [0.10, 0.50, 0.80, 0.90])),
                residual_ridge_eps=float(fc.get("residual_ridge_eps", 1.0e-6)),
                season_length=int(fc.get("season_length", 7)),
                m5_history_days=int(fc.get("m5_history_days", 730)),
            ),
            reconciliation=ReconciliationConfig(
                methods=tuple(
                    str(m)
                    for m in rc.get(
                        "methods",
                        ["bottom_up", "top_down", "ols", "mint_wls", "mint_shrink"],
                    )
                ),
                nnls_enabled=bool(rc.get("nnls_enabled", True)),
                bootstrap_samples=int(rc.get("bootstrap_samples", 500)),
                fista_max_iter=int(rc.get("fista_max_iter", 500)),
                fista_tol=float(rc.get("fista_tol", 1.0e-6)),
            ),
            verification=VerificationConfig(
                nixtla_atol=float(vf.get("nixtla_atol", 1.0e-5)),
                coherence_atol=float(vf.get("coherence_atol", 1.0e-6)),
            ),
            newsvendor_cost_usd=NewsvendorCostConfig(
                stockout_cost_per_unit=float(nv.get("stockout_cost_per_unit", 4.50)),
                holding_spoilage_per_unit=float(nv.get("holding_spoilage_per_unit", 1.00)),
            ),
            profiling=ProfilingConfig(
                max_ram_gb=float(pf.get("max_ram_gb", 6.0)),
                dense_inv_max_m=int(pf.get("dense_inv_max_m", 1500)),
            ),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"Invalid config value type in {cfg_path}: {exc}") from exc

    _validate_config(cfg)
    return cfg


def set_global_seed(seed: int = 42) -> np.random.Generator:
    """Fix global random seeds for Python and NumPy and return a dedicated Generator."""
    if seed < 0:
        raise ConfigurationError(f"seed must be non-negative, got {seed}.")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)
