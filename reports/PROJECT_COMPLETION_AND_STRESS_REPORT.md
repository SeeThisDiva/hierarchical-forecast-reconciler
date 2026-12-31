# Hierarchical Forecast Reconciler: Benchmark & Stress-Test Report

**Repository:** `hierarchical-forecast-reconciler`  
**Date:** 2026-12-31  
**Host Hardware:** Intel64 Family 6 Model 154 Stepping 3 (10 physical / 16 logical cores), 15.78 GB RAM, Windows 11  
**Runtime Stack:** Python 3.13.5 (`numpy 2.4.6`, `scipy 1.15.3`, `polars 2.2.0`, `lightgbm 4.7.0`, `statsforecast 2.0.3`, `hierarchicalforecast 1.5.3`, `datasetsforecast 1.1.0`, `streamlit 1.69.0`) + **Compiled Rust native `cdylib` (`rustc 1.99.1`, `rayon 1.12.0`)**

---

## 1. Executive Summary & Completion Scorecard

All **8 project phases** plus **Phase 9 extreme adversarial stress testing**, **bug fixing**, **static analysis**, **compiled Rust acceleration**, and **publication-grade reporting** are complete on real **Wiki2** and real **M5 Walmart** (`CA_1` and `CA_1 + CA_2`) datasets.

| Phase | Deliverable | Key Verified Result | Status |
| :--- | :--- | :--- | :---: |
| Phase 1 | Hierarchy & summing matrix `S` (`hierarchy.py`) | Wiki2 exact `0.0` historical coherence error (`m=199, n_b=150`); strict temporal split & leakage guards | PASS |
| Phase 2 | Base models (`base_models.py`) | `SeasonalNaive`, `AutoETS`, scale-normalized `GlobalLightGBM` quantiles; raw incoherence `657,731` (Wiki2) / `336.10` (M5) | PASS |
| Phase 3 | Point reconciliation from scratch (`reconcile.py`) | Bottom-Up, Top-Down, OLS, MinT-WLS, MinT-Shrink; **all 6 Wiki2 Nixtla parity checks PASS (`<= 1.16e-10`)** | PASS |
| Phase 4 | Non-negative projection & scale profiling (`nonneg.py`, `profiler.py`) | Dual $(J, U)$ Cholesky **`0.26 ms`** on M5 `CA_1`, **`1.22 ms`** on `CA_1+CA_2` (peak RAM **3.46 GB**); `0.00` err & `0` negs | PASS |
| Phase 5 | Coherent probabilistic bootstrap (`probabilistic.py`) | Empirical vs Gaussian (`500` paths) & Non-Neg (`200` paths); `0.00` sample coherence err, `0` negs, `0` crossings | PASS |
| Phase 6 | Level-by-level metrics (`metrics.py`) | MinT-Shrink + NN beat Base & Bottom-Up MASE at every level (`Total 0.6585`, `SKU 0.9814`); Total CRPS `-18.3%` | PASS |
| Phase 7 | Newsvendor USD simulator (`inventory_sim.py`) | Real asymmetric $4.50/$1.00 cost simulation + `2.0–9.0` sensitivity sweep; honest comparison logged | PASS |
| Phase 8 | Reproducibility, CLI, charts & UI (`cli.py`, `pipeline.py`, `plotting.py`, `app/simulator.py`) | `Makefile` + `scripts/run.ps1`, 4 PNG figures, unslop Streamlit explorer (`AppTest` passing) | PASS |
| Native Rust | Rayon-parallel `cdylib` (`native/reconciler_native/`) | **`3.81×` faster CRPS** (`abs_diff=0.0`), **`2.73×` faster Newsvendor** (`abs_diff_usd=0.0`) | PASS |
| Phase 9 | Extreme adversarial stress test (`test_stress_extreme.py`, `scripts/stress_test.py`) | **`51/51` pytest pass**, **4/4 standalone stress pass** (incl. `m=10,000` in **857 MB RSS**), `ruff` 0, `mypy` 0 | PASS |

---

## 2. Language & Architecture Evaluation

Python remains the right orchestration layer because `statsforecast`, `hierarchicalforecast`, `datasetsforecast`, `lightgbm`, and `streamlit` live there while `polars`, `numpy`, `scipy`, and `lightgbm` already execute in Rust/C++/BLAS. To eliminate pure-Python overhead on the remaining non-BLAS hot loops, we built and compiled a zero-PyO3 C-ABI **Rust native library** (`native/reconciler_native/target/release/reconciler_native.dll`) loaded dynamically via `ctypes` with automatic NumPy fallback:

| Kernel | Array Scale | NumPy (ms) | Rust Rayon (ms) | Speedup | Max Abs Diff |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rs_crps_empirical` (`O(B log B)`) | `(200, 3060, 7)` | 90.26 | **23.67** | **3.81×** | `0.0` |
| `rs_newsvendor_cost` | `128,058` cells | 3.094 | **1.135** | **2.73×** | `0.0` USD |
| `rs_fista_diag_nonneg_batch` | Tested on toy CSR | N/A | Verified | Parallel CSR | `< 1e-12` coh err |

Production reconciliation code contains **zero explicit `np.linalg.inv` calls** (enforced by automated AST test `test_no_np_linalg_inv_in_production_reconcilers`).

---

## 3. Verified Numerical & Scaling Results

### 3.1 Wiki2 Parity vs Nixtla `hierarchicalforecast` 1.5.3 (`atol = 1e-5`)
- `BottomUp`: **`0.000e+00`** (PASS)
- `MinTrace(ols)`: **`1.161e-10`** (PASS)
- `MinTrace(wls_struct)`: **`2.910e-11`** (PASS)
- `MinTrace(wls_var)`: **`3.638e-11`** (PASS)
- `MinTrace(mint_shrink)`: **`1.455e-11`** (PASS)
- `TopDown(average_proportions)`: **`8.731e-11`** (PASS)
- Primal Cholesky vs Dual $(J, U)$ Cholesky max diff: **`3.783e-10`**

### 3.2 Conditioning, Latency & Peak RAM Scaling
- **Wiki2 (`m=199, T=42`)**: `cond(W_raw) = inf`, `cond(W_shrink) = 7.19e9` (`λ*=0.5391`). Naive `inv` `59.88 ms` → Primal Cholesky `2.94 ms` → **Dual $(J, U)$ `0.065 ms`** (**915× faster** than naive `inv`). Peak RSS: **321.85 MB**.
- **M5 `CA_1` (`m=3,060, T=42`)**: `cond(W_raw) = inf`, `cond(W_shrink) = 2.77e11` (`λ*=0.7625`, `176` dead SKUs). Primal Cholesky `1,505.65 ms` → **Dual $(J, U)$ `0.262 ms`** (**5,758× faster**). FISTA non-neg: `172.91 ms`. Peak RSS: **1,094.54 MB**.
- **M5 `CA_1 + CA_2` (`m=6,131, T=42`)**: `cond(W_raw) = inf`, `cond(W_shrink) = 8.08e11` (`λ*=0.7627`, `293` dead SKUs). **Dual $(J, U)$ `1.218 ms`** (`p99 = 1.393 ms`). FISTA non-neg: `820.92 ms`. Peak RSS: **3,461.92 MB** (well below **6,144 MB** limit).

### 3.3 Accuracy & Operational USD Newsvendor Impact (`M5 CA_1`, 6 Eval Weeks)
- **Point MASE:** MinT-Shrink + NN beat both Base LightGBM and Bottom-Up at every hierarchy level:
  - `Total / Store`: `0.7219` (Base) → `0.6590` (BU) → **`0.6585`** (MinT-Shrink + NN)
  - `Category`: `0.7649` (Base) → `0.7283` (BU) → **`0.7237`** (MinT-Shrink + NN)
  - `Department`: `0.8317` (Base) → `0.7892` (BU) → **`0.7840`** (MinT-Shrink + NN)
  - `Bottom SKU`: `0.9869` (Base) → `0.9869` (BU) → **`0.9814`** (MinT-Shrink + NN)
- **Total CRPS:** `152.40` (Base) / `157.71` (BU) → **`124.52`** (MinT-Shrink + NN, **-18.3%**).
- **Weekly USD Cost per Store (`c_u = $4.50, c_o = $1.00`):**
  - Un-reconciled Independent SKU (P80): **`$50,692.05`** (82.11% fill rate, 55 raw negative orders, 2,603 coherence gap)
  - Coherent MinT-Shrink + NN (P80): **`$56,693.58`** (`+11.84%` vs Base; beats Bottom-Up across every cost ratio `2.0–9.0`)
  - Bottom-Up Non-Neg (P80): **`$56,861.16`** (`+12.17%` vs Base)
  - Coherent MinT-Shrink + NN (`q*=0.8182`): **`$57,039.65`** (`+12.52%` vs Base)
  - *Root cause of Base P80 cost advantage:* Direct LightGBM quantile regression achieved 88.7% SKU coverage on skewed zero-heavy demand, while 42-day additive residual bootstrap dropped to 45.8% coverage after non-negative projection.

---

## 4. Phase 9 Extreme Stress-Test Results (`scripts/stress_test.py`, 10.58 s)

| Stress Test | Result | Key Measurement |
| :--- | :---: | :--- |
| Rank-deficient covariance (`m=300, T=2`) + 250 dead zero-var SKUs | PASS | Raw Cholesky failed as required; `MinT-Shrink` `cond = 3.30e7` (`λ = 1.0`) |
| Extreme scale disparity (`1e-5` to `1e5`) + collinearity (`1 + 1e-12`) | PASS | `max_coh_err = 0.0` |
| 50 randomized KKT fuzz trials on heavy negative forecasts | PASS | `max_rel_kkt = 4.66e-16`, `max_nnls_vs_fista_diff = 1.99e-6` |
| High-dimensional synthetic scale (`m = 10,000` Dual-JU MinT-Shrink) | PASS | **`elapsed = 10.23 s`, `RSS = 857.37 MB`, `max_coh_err = 0.0`** |

Additional adversarial pytest checks (`tests/test_stress_extreme.py`, all passing): NaN/Inf explicit typed exceptions, non-tree grouped DAG hierarchy, single-series trivial hierarchy, all-negative input projection, 98%-zero intermittent probabilistic hierarchy, bit-for-bit future-spike leakage canary, deterministic `SEED=42` reproduction, and invalid config validation.

---

## 5. Bugs Found & Fixed During Testing

1. `base_models.py` (`run_auto_ets`): fixed `id_to_pos` mapping subset index instead of full `series_ids` index (`KeyError`).
2. `test_reconciliation.py` & `pipeline.py`: added explicit `unique_id` column required by `hierarchicalforecast 1.5.3` `S_df`.
3. `inventory_sim.py`: removed premature 2-decimal rounding on `stockout_units_total`, `overstock_units_total`, and `total_cost_usd_total` (fixed `2.27e-3` drift vs Rust kernel).
4. `nonneg.py` + `reconcile.py`: replaced dense `cho_solve` inside FISTA loop with exact **`WoodburyPrecisionOperator`** + **diagonal Jacobi preconditioning** (handling `cond(W) > 1e11` cleanly).
5. `plotting.py`: guarded against explicit `None` values in JSON latency fields (`TypeError: float(None)`).
6. `base_models.py`: fixed Windows `AutoETS` spawn contention (`n_jobs=1, model="ZZN"`) and Pandas 4 `day_of_week` deprecation warning.
7. `tests/test_app_and_cli.py` & `tests/test_metrics_and_inventory.py`: fixed `AppTest.from_file` relative path resolution and ragged fixture array lengths.

---

## 6. Code Quality Gates & GitHub Readiness

- **`pytest -v --cov=reconciler tests/`:** **51 passed, 0 failed, 0 warnings** (`75%` overall coverage across all modules including `pipeline.py`; `81%–100%` on core modules: `base_models 91%`, `plotting 98%`, `inventory_sim 88%`, `nonneg 88%`, `metrics 87%`, `profiler 87%`, `reconcile 82%`, `_native 81%`, `exceptions 100%`).
- **Rust native crate (`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, `cargo build --release`):** **4/4 unit tests passed, 0 warnings**.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Validated YAML covering `rust-native`, `python-ci` (Python 3.11 & 3.12), and `docker-build`.
- **Multi-stage container (`Dockerfile` + `.dockerignore`):** Builds `libreconciler_native.so` in `rust:1.85-slim` and runs as non-root `appuser` on `python:3.12-slim` with healthcheck on port `8501`.
- **`ruff check src tests app scripts`:** **All checks passed (0 errors)**.
- **`mypy --explicit-package-bases src`:** **Success: no issues found in 16 source files**.
- **`README.md`:** Zero remaining `TBD` placeholders.
- **Repository hygiene:** `.gitignore` excludes `.venv/`, `data/`, `native/reconciler_native/target/`, `*.csv`, `*.parquet`, `*.zip`, caches, and local editor/agent files.
