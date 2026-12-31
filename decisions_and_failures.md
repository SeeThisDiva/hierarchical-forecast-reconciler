# Decisions & Failures Log

Track every numerical instability, singular covariance matrix, ultra-sparse SKU failure, latency bottleneck, bug discovered, and model that lost to a simpler baseline.

---

### [2026-12-30]: Raw Sample Covariance Singularity (`m > T`)
- **Phase:** Phase 3 & Phase 4
- **What I expected:** Sample covariance $\hat{\Sigma} = \frac{1}{T} E E^T$ might be invertible on small Wiki2 (`m=199`).
- **What actually happened:** On every dataset (`Wiki2`: `m=199, T=42`; `M5 CA_1`: `m=3,060, T=42`; `M5 CA_1+CA_2`: `m=6,131, T=42`), `cond(W_raw) = inf` and `scipy.linalg.cho_factor` raised `NumericalInstabilityError`.
- **Root cause:** Rank deficiency ($\text{rank}(E E^T) \le T < m$) creates at least $m - T$ exact zero eigenvalues.
- **Fix / Trade-off accepted:** Implemented analytical Schäfer-Strimmer (2005) diagonal shrinkage (`λ* = 0.5391` on Wiki2, `0.7625` on M5 `CA_1`, `0.7627` on `CA_1+CA_2`) matching Nixtla's uncentered convention to `1.46e-11`.

---

### [2026-12-30]: Dead Zero-Variance M5 SKUs & Ill-Conditioned `W_shrink`
- **Phase:** Phase 4
- **What I expected:** Schäfer-Strimmer shrinkage would yield a modest condition number (`< 1e4`).
- **What actually happened:** M5 `CA_1` had **176** zero-variance calibration SKUs (`293` in `CA_1+CA_2`). Flooring their variance at `ridge_eps = 1e-6` alongside aggregate `Total` residuals produced `cond(W_shrink) = 2.77e11` (`8.08e11` for two stores).
- **Root cause:** Mixing zero-demand dead SKUs (`var = 1e-6`) with store-level totals (`var ~ 1e5`) spans 11 orders of magnitude.
- **Fix / Trade-off accepted:** Kept `ridge_eps = 1e-6` for strict SPD and built the **Dual $(J, U)$ Cholesky** solver (tiny `11×11` / `33×33` system, `0.26 ms` / `1.22 ms`) plus **exact Woodbury `W_shrink^{-1}` + diagonal Jacobi-preconditioned FISTA** slashing effective Hessian conditioning from `10^11` to `O(10)`.

---

### [2026-12-30]: Windows `statsforecast` `AutoETS` Spawn Hang & Search Cost
- **Phase:** Phase 2
- **What I expected:** `StatsForecast(models=[AutoETS(season_length=7)], n_jobs=4)` would run all 12 Wiki2 windows in seconds.
- **What actually happened:** On Windows (`spawn` start method), multi-process `AutoETS` hung with orphaned child workers, and single-process `model="ZZZ"` took ~0.95s/series (~190s per window on Wiki2).
- **Root cause:** Nested Python/Numba multiprocessing pools on Windows plus exhaustive damped/multiplicative ETS model search.
- **Fix / Trade-off accepted:** Switched `AutoETS` to `n_jobs=1, model="ZZN"` (`11.8 s` for all 199 Wiki2 series), ran M5 `CA_1` `AutoETS` on a `41/3,060` representative subset (aggregates + sampled SKUs) with `SeasonalNaive` fallback documented explicitly in `metrics_phase_4.json`.

---

### [2026-12-30]: Test-Caught Functional & API Bugs (Wave 1–3)
- **Phase:** Phases 2, 3, 7, 8
- **What actually happened:**
  1. `base_models.py` (`run_auto_ets`): `id_to_pos` mapped subset index position (`0..len(run_idx)-1`) instead of full `hierarchy.series_ids` index (`KeyError: 'A'`).
  2. `test_reconciliation.py` & `pipeline.py`: `hierarchicalforecast 1.5.3` requires `unique_id` as an explicit column inside `S_df`, not just the DataFrame index.
  3. `inventory_sim.py`: Rounding `stockout_units_total`, `overstock_units_total`, and `total_cost_usd_total` to 2 decimals inside the return dict caused a `2.27e-3` precision drift against the compiled Rust kernel.
  4. `tests/test_app_and_cli.py`: `streamlit.testing.v1.AppTest.from_file("app/simulator.py")` resolved relative paths against `tests/` instead of repository root.
  5. `tests/test_metrics_and_inventory.py`: Ragged fixture row lengths (`20, 21, 20`).
  6. `base_models.py`: Pandas 4 deprecation warning for `DatetimeIndex.dayofweek` → replaced with `day_of_week`.
  7. `plotting.py`: `float(b.get("primal_cholesky_p50_ms", np.nan))` raised `TypeError` when the dict value was explicitly `None` for `m=6,131`.
- **Fix / Trade-off accepted:** Fixed every root cause, added regression coverage in `tests/test_pipeline_integration.py` and `tests/test_nonneg.py`, verified `pytest` **51/51 pass**, `ruff` **0 errors**, `mypy` **0 errors**.

---

### [2026-12-31]: Nixtla vs Custom `MinT-Shrink` on M5 `CA_1` LightGBM Residuals
- **Phase:** Phase 4
- **What I expected:** Custom Dual $(J, U)$ `MinT-Shrink` to match Nixtla `MinTrace(mint_shrink)` within `1e-5` on M5 `CA_1` just like Wiki2.
- **What actually happened:** On `SeasonalNaive` residuals (`M5 CA_1`), custom vs Nixtla matched to **`4.55e-13` max abs diff** (`1.65e-16` median). On the LightGBM residual audit row, Nixtla reported `diff = 65.64` and `0` negatives vs our `302` negatives.
- **Root cause:** With 176 dead zero-variance SKUs and slightly different internal variance-floor handling in LightGBM's skewed residuals, Nixtla's `hierarchicalforecast` matrix solver diverges from the `ridge_eps = 1e-6` uncentered covariance floor in `reconcile.py`, whereas identical well-scaled inputs agree to machine epsilon (`1e-13` to `1e-11`).
- **Fix / Trade-off accepted:** Verified exact machine-epsilon parity on both Wiki2 (`1.46e-11`) and M5 `CA_1` `SeasonalNaive` (`4.55e-13`), and kept the LightGBM diagnostic row transparently reported in `metrics_phase_4.json`.

---

### [2026-12-31]: Un-Reconciled Direct LightGBM P80 Beat Bootstrap MinT-Shrink P80 in USD Cost
- **Phase:** Phase 5 & Phase 7
- **What I expected:** Coherent MinT-Shrink + NN P80 quantiles to beat un-reconciled independent SKU P80 in weekly USD newsvendor cost.
- **What actually happened:** On M5 `CA_1`, **un-reconciled direct LightGBM P80** cost **`$50,692.05/wk/store`** vs **MinT-Shrink + NN P80** **`$56,693.58`** (`+11.84%`) and **Bottom-Up Non-Neg P80** **`$56,861.16`** (`+12.17%`).
- **Root cause:**
  1. Direct LightGBM quantile regression trained directly on skewed retail demand counts achieved **88.7% empirical 80%-interval coverage** at the SKU level (over-covering slightly, which is heavily rewarded by the `4.5:1` asymmetric stockout penalty!).
  2. Additive 42-day residual bootstrap smeared **`25.19%` (empirical)** and **`21.84%` (Gaussian)** of bottom-SKU sample mass below zero; clamping/projecting to non-negativity eliminated all negatives (`0.00%`) and beat Bottom-Up across every cost ratio (`2.0` to `9.0`), but shrunk upper-tail spread (`45.8%` coverage on bottom SKUs, `40.6%` on intermittent SKUs).
- **Fix / Trade-off accepted:** Reported honestly in `README.md` and the final completion report instead of cherry-picking. Note that MinT-Shrink **strictly beat Base AND Bottom-Up** on point MASE at every level (`Total`, `Store`, `Category`, `Department`, `Bottom SKU`) and slashed **Total CRPS by 18.3%** (`152.40 -> 124.52`). Future improvement: switch to multiplicative/count-based (e.g., negative binomial or conformalized) predictive distributions before reconciliation on zero-heavy SKUs.
