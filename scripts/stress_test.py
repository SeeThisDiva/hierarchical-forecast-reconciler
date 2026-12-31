"""Standalone Phase 9 extreme adversarial stress runner emitting JSON audit report."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import scipy.sparse as sp

from reconciler.exceptions import NumericalInstabilityError
from reconciler.nonneg import (
    check_kkt_optimality,
    reconcile_nonneg_fista,
    reconcile_nonneg_whitened_nnls,
)
from reconciler.profiler import get_hardware_metadata, get_process_rss_mb, matrix_condition_number
from reconciler.reconcile import (
    estimate_raw_covariance,
    estimate_schafer_strimmer_covariance,
    reconcile_mint_cholesky,
    reconcile_mint_dual_ju,
)


def _random_tree_S(n_b: int, n_groups: int, seed: int) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows: list[int] = [0] * n_b
    cols: list[int] = list(range(n_b))
    r = 1
    assign = rng.integers(0, n_groups, size=n_b)
    for g in range(n_groups):
        members = np.where(assign == g)[0]
        if members.size > 0:
            rows.extend([r] * members.size)
            cols.extend(members.tolist())
            r += 1
    n_agg = r
    rows.extend((n_agg + np.arange(n_b)).tolist())
    cols.extend(np.arange(n_b).tolist())
    S = sp.csc_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_agg + n_b, n_b))
    return S, np.arange(n_agg, n_agg + n_b, dtype=np.int64), np.arange(n_agg, dtype=np.int64)


def main() -> int:
    t0 = time.perf_counter()
    report: dict[str, Any] = {"tests": []}
    rng = np.random.default_rng(2026)

    def record(name: str, passed: bool, details: dict[str, Any]) -> None:
        report["tests"].append({"name": name, "passed": bool(passed), "details": details})

    # 1. Rank-deficient covariance (m=300, T=2) + 80% zero-var dead SKUs
    E_rd = rng.normal(0.0, 2.0, size=(300, 2))
    W_raw = estimate_raw_covariance(E_rd)
    raw_failed = False
    try:
        reconcile_mint_cholesky(np.ones((300, 1)), sp.eye(300, format="csc"), W_raw)
    except NumericalInstabilityError:
        raw_failed = True
    E_rd[50:, :] = 0.0
    W_sh, lam, z_cnt = estimate_schafer_strimmer_covariance(E_rd)
    cond_sh = matrix_condition_number(W_sh)
    record(
        "rank_deficient_and_dead_skus",
        raw_failed and np.isfinite(cond_sh),
        {"raw_cholesky_failed": raw_failed, "shrink_cond": cond_sh, "lambda": lam, "zero_var": z_cnt},
    )

    # 2. Extreme scale disparity (1e-5 to 1e5) + collinearity
    S, b_idx, a_idx = _random_tree_S(24, 4, seed=2)
    m = S.shape[0]
    scales = np.geomspace(1.0e-5, 1.0e5, num=m)
    E_sc = rng.normal(size=(m, 40)) * scales[:, None]
    E_sc[b_idx[1]] = E_sc[b_idx[0]] * (1.0 + 1.0e-12)
    W_sc, _, _ = estimate_schafer_strimmer_covariance(E_sc, ridge_eps=1.0e-12)
    y_sc = reconcile_mint_dual_ju(
        rng.normal(size=(m, 3)) * scales[:, None], S, W_sc, b_idx, a_idx, allow_ridge_fallback=True
    )
    coh_sc = float(np.max(np.abs(y_sc - S @ y_sc[b_idx, :])))
    record("scale_disparity_collinearity", np.all(np.isfinite(y_sc)) and coh_sc < 1.0e-6, {"max_coh_err": coh_sc})

    # 3. 50 randomized KKT fuzz trials on heavy negative forecasts
    max_kkt = 0.0
    max_gap = 0.0
    all_ok = True
    for trial in range(50):
        St, bt, at = _random_tree_S(12, 3, seed=trial + 10)
        mt = St.shape[0]
        Et = rng.normal(0.0, 2.0, size=(mt, 25))
        Wt, _, _ = estimate_schafer_strimmer_covariance(Et)
        Yt = rng.normal(-3.0, 4.0, size=(mt, 1))
        y_nn = reconcile_nonneg_whitened_nnls(Yt, St, Wt, bt, at, fast_path=False)
        y_fi = reconcile_nonneg_fista(Yt, St, Wt, bt, at, max_iter=600, tol=1.0e-7)
        assert isinstance(y_nn, np.ndarray) and isinstance(y_fi, np.ndarray)
        L = np.linalg.cholesky(Wt)
        A = scipy.linalg.solve_triangular(L, St.toarray(), lower=True)
        u = scipy.linalg.solve_triangular(L, Yt[:, 0], lower=True)
        kkt = check_kkt_optimality(A, u, y_nn[bt, 0], atol=1.0e-5)
        max_kkt = max(max_kkt, float(kkt["relative_max_violation"]))
        max_gap = max(max_gap, float(np.max(np.abs(y_nn - y_fi))))
        if not kkt["is_optimal"] or float(np.min(y_fi)) < -1.0e-12:
            all_ok = False
    record("nonneg_kkt_fuzz_50", all_ok, {"max_rel_kkt": max_kkt, "max_nnls_vs_fista_diff": max_gap})

    # 4. High-dimensional m=10,000 Dual-JU scale stress (no dense inv!)
    t_hd = time.perf_counter()
    S_hd, b_hd, a_hd = _random_tree_S(9970, 29, seed=333)
    m_hd = S_hd.shape[0]
    E_hd = rng.normal(0.0, 1.0, size=(m_hd, 42)).astype(np.float64)
    W_hd, lam_hd, _ = estimate_schafer_strimmer_covariance(E_hd)
    y_hd = rng.normal(5.0, 2.0, size=(m_hd, 7))
    rec_hd = reconcile_mint_dual_ju(y_hd, S_hd, W_hd, b_hd, a_hd)
    coh_hd = float(np.max(np.abs(rec_hd - S_hd @ rec_hd[b_hd, :])))
    hd_ms = (time.perf_counter() - t_hd) * 1000.0
    rss_mb = get_process_rss_mb()
    record(
        "high_dim_m10000_dual_ju",
        coh_hd < 1.0e-6 and rss_mb < 6144.0,
        {"m": m_hd, "elapsed_ms": round(hd_ms, 2), "rss_mb": round(rss_mb, 2), "max_coh_err": coh_hd, "lambda": round(lam_hd, 6)},
    )

    all_passed = all(t["passed"] for t in report["tests"])
    report["all_passed"] = all_passed
    report["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    report["hardware"] = get_hardware_metadata().__dict__

    out = Path("reports/stress_test_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
