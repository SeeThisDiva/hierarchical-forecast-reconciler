"""Optional Rust FFI bridge (`reconciler_native.dll/.so`) with clean NumPy fallback."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from reconciler.inventory_sim import NewsvendorConfig, simulate_inventory_policy
from reconciler.metrics import crps_empirical


def _candidate_lib_paths() -> list[Path]:
    root = Path(__file__).resolve().parents[2]
    rel = root / "native" / "reconciler_native" / "target" / "release"
    if sys.platform == "win32":
        return [rel / "reconciler_native.dll"]
    if sys.platform == "darwin":
        return [rel / "libreconciler_native.dylib"]
    return [rel / "libreconciler_native.so"]


def _load_native_lib() -> ctypes.CDLL | None:
    for path in _candidate_lib_paths():
        if path.exists():
            try:
                lib = ctypes.CDLL(str(path))
                lib.rs_crps_empirical.argtypes = [
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_double),
                ]
                lib.rs_crps_empirical.restype = ctypes.c_int

                lib.rs_newsvendor_cost.argtypes = [
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_size_t,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                ]
                lib.rs_newsvendor_cost.restype = ctypes.c_int

                lib.rs_fista_diag_nonneg_batch.argtypes = [
                    ctypes.POINTER(ctypes.c_int64),
                    ctypes.POINTER(ctypes.c_int64),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_size_t,
                    ctypes.c_double,
                    ctypes.c_size_t,
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_double),
                ]
                lib.rs_fista_diag_nonneg_batch.restype = ctypes.c_int
                return lib
            except OSError:
                return None
    return None


_NATIVE_LIB = _load_native_lib()


def has_native_rust_backend() -> bool:
    """Return True when the compiled Rust cdylib is loaded and active."""
    return _NATIVE_LIB is not None


def crps_empirical_fast(
    y_true: np.ndarray,
    samples: np.ndarray,
    sample_axis: int = 0,
) -> float:
    """Compute exact O(B log B) CRPS via Rayon-parallel Rust if built, else NumPy."""
    if _NATIVE_LIB is None:
        return crps_empirical(y_true, samples, sample_axis=sample_axis)

    yt = np.ascontiguousarray(y_true, dtype=np.float64).reshape(-1)
    xs = np.moveaxis(np.asarray(samples, dtype=np.float64), sample_axis, -1)
    n_items = int(yt.size)
    n_samples = int(xs.shape[-1])
    s_contig = np.ascontiguousarray(xs.reshape(n_items, n_samples), dtype=np.float64)
    out = ctypes.c_double(0.0)
    rc = _NATIVE_LIB.rs_crps_empirical(
        yt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s_contig.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_items,
        n_samples,
        ctypes.byref(out),
    )
    if rc != 0:
        raise RuntimeError(f"rs_crps_empirical returned error code {rc}.")
    return float(out.value)


def newsvendor_cost_fast(
    y_true_bottom: np.ndarray,
    order_qty_bottom: np.ndarray,
    config: NewsvendorConfig,
) -> dict[str, float]:
    """Compute asymmetric newsvendor cost totals via Rayon-parallel Rust if built, else NumPy."""
    if _NATIVE_LIB is None:
        res = simulate_inventory_policy(y_true_bottom, order_qty_bottom, config)
        return {
            "stockout_units": float(res["stockout_units_total"]),
            "overstock_units": float(res["overstock_units_total"]),
            "total_cost_usd": float(res["total_cost_usd_total"]),
        }

    yt = np.ascontiguousarray(y_true_bottom, dtype=np.float64).reshape(-1)
    qo = np.ascontiguousarray(order_qty_bottom, dtype=np.float64).reshape(-1)
    if yt.size != qo.size:
        raise ValueError("y_true_bottom and order_qty_bottom must have matching sizes.")
    su = ctypes.c_double(0.0)
    ou = ctypes.c_double(0.0)
    tc = ctypes.c_double(0.0)
    rc = _NATIVE_LIB.rs_newsvendor_cost(
        yt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        qo.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(yt.size),
        float(config.stockout_cost),
        float(config.holding_cost),
        ctypes.byref(su),
        ctypes.byref(ou),
        ctypes.byref(tc),
    )
    if rc != 0:
        raise RuntimeError(f"rs_newsvendor_cost returned error code {rc}.")
    return {
        "stockout_units": float(su.value),
        "overstock_units": float(ou.value),
        "total_cost_usd": float(tc.value),
    }


def fista_diag_nonneg_batch_rust(
    Y_hat: np.ndarray,
    S_csr: sp.csr_matrix,
    inv_w: np.ndarray,
    step_size: float,
    max_iter: int = 300,
    tol: float = 1.0e-6,
) -> np.ndarray:
    """Run Rayon-parallel Rust FISTA for diagonal-weighted non-negative reconciliation."""
    if _NATIVE_LIB is None:
        raise RuntimeError("reconciler_native Rust library is not compiled.")

    csr = S_csr.tocsr()
    m, n_b = csr.shape
    Y2 = np.asarray(Y_hat, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    n_cols = int(Y2.shape[1])

    indptr = np.ascontiguousarray(csr.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(csr.indices, dtype=np.int64)
    iw = np.ascontiguousarray(inv_w, dtype=np.float64)
    # Row-major [n_cols, m] == transpose of (m, n_cols)
    y_cm = np.ascontiguousarray(Y2.T, dtype=np.float64)
    out_cm = np.empty((n_cols, n_b), dtype=np.float64)

    rc = _NATIVE_LIB.rs_fista_diag_nonneg_batch(
        indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        m,
        n_b,
        iw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        y_cm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_cols,
        float(step_size),
        int(max_iter),
        float(tol),
        out_cm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"rs_fista_diag_nonneg_batch returned error code {rc}.")
    return out_cm.T
