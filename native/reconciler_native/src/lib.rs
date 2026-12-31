//! Native Rust kernels for hierarchical forecast reconciliation.
//!
//! Provides zero-dependency, C-ABI-compatible (`cdylib`) hot-loop primitives callable
//! from Python via `ctypes` (no PyO3 compile overhead or version lock):
//! - `rs_fista_nonneg_batch`: Batched FISTA with adaptive gradient restart solving
//!   `min_{b >= 0} 0.5 (S b - y)^T W^{-1} (S b - y)` over diagonal/SPD weights using Rayon.
//! - `rs_crps_empirical`: Exact `O(B log B)` sorted-sample CRPS across all series/horizons
//!   in parallel using Rayon.
//! - `rs_newsvendor_cost`: Vectorized asymmetric newsvendor cost simulation.
//!
//! Safety: all raw pointer inputs are validated for nullness and non-negative lengths.

use rayon::prelude::*;
use std::slice;

/// Exact O(B log B) empirical Continuous Ranked Probability Score (CRPS).
///
/// `samples`: row-major `[n_items, n_samples]` (contiguous f64)
/// `y_true`: length `n_items`
/// `out_mean`: pointer to single f64 receiving mean CRPS across all items.
/// Returns 0 on success, -1 on invalid pointer/dimensions.
///
/// # Safety
/// Callers must ensure `y_true` points to at least `n_items` readable `f64` values,
/// `samples` points to at least `n_items * n_samples` readable `f64` values, and
/// `out_mean` points to a valid writable `f64`.
#[no_mangle]
pub unsafe extern "C" fn rs_crps_empirical(
    y_true: *const f64,
    samples: *const f64,
    n_items: usize,
    n_samples: usize,
    out_mean: *mut f64,
) -> i32 {
    if y_true.is_null() || samples.is_null() || out_mean.is_null() || n_items == 0 || n_samples == 0
    {
        return -1;
    }
    let y_slice = slice::from_raw_parts(y_true, n_items);
    let s_slice = slice::from_raw_parts(samples, n_items * n_samples);
    let b_f = n_samples as f64;
    let b2_f = b_f * b_f;

    let total: f64 = (0..n_items)
        .into_par_iter()
        .map(|item| {
            let y = y_slice[item];
            let base = item * n_samples;
            let mut row = Vec::with_capacity(n_samples);
            let mut term1 = 0.0_f64;
            for j in 0..n_samples {
                let x = s_slice[base + j];
                term1 += (x - y).abs();
                row.push(x);
            }
            term1 /= b_f;
            row.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mut term2 = 0.0_f64;
            for (idx, x) in row.iter().enumerate() {
                let i = (idx + 1) as f64;
                term2 += (2.0 * i - b_f - 1.0) * (*x);
            }
            term2 /= b2_f;
            let val = term1 - term2;
            if val > 0.0 {
                val
            } else {
                0.0
            }
        })
        .sum();

    *out_mean = total / (n_items as f64);
    0
}

/// Vectorized asymmetric newsvendor cost simulation across `n_items`.
///
/// Computes total stockout units, overstock units, and total cost (USD).
///
/// # Safety
/// Callers must ensure `y_true` and `orders` each point to at least `n_items` readable
/// `f64` values, and all three output pointers reference valid writable `f64` memory.
#[no_mangle]
pub unsafe extern "C" fn rs_newsvendor_cost(
    y_true: *const f64,
    orders: *const f64,
    n_items: usize,
    stockout_cost: f64,
    holding_cost: f64,
    out_stockout_units: *mut f64,
    out_overstock_units: *mut f64,
    out_total_cost: *mut f64,
) -> i32 {
    if y_true.is_null()
        || orders.is_null()
        || out_stockout_units.is_null()
        || out_overstock_units.is_null()
        || out_total_cost.is_null()
        || n_items == 0
    {
        return -1;
    }
    let y = slice::from_raw_parts(y_true, n_items);
    let q = slice::from_raw_parts(orders, n_items);

    let (su, ou) = (0..n_items)
        .into_par_iter()
        .map(|i| {
            let eff = if q[i] > 0.0 { q[i] } else { 0.0 };
            let diff = y[i] - eff;
            if diff > 0.0 {
                (diff, 0.0)
            } else {
                (0.0, -diff)
            }
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

    *out_stockout_units = su;
    *out_overstock_units = ou;
    *out_total_cost = su * stockout_cost + ou * holding_cost;
    0
}

/// Parallel batched non-negative FISTA projection for diagonal-weighted WLS/MinT.
///
/// Solves `min_{b >= 0} 0.5 (S b - y)^T diag(inv_w) (S b - y)` using CSR `S` matrix
/// and adaptive gradient restart across `n_cols` forecast/bootstrap columns via Rayon.
///
/// `y_hat`: column-major `[n_cols, m]` (each column contiguous length `m`).
/// `out_b`: column-major `[n_cols, n_b]`.
///
/// # Safety
/// Callers must ensure `indptr` has length `m + 1` with `indptr[m] >= 0`, `indices`
/// has length `indptr[m]` with every entry in `[0, n_b)`, `inv_w` has length `m`,
/// `y_hat` has length `n_cols * m`, and `out_b` has writable length `n_cols * n_b`.
#[no_mangle]
pub unsafe extern "C" fn rs_fista_diag_nonneg_batch(
    indptr: *const i64,
    indices: *const i64,
    m: usize,
    n_b: usize,
    inv_w: *const f64,
    y_hat: *const f64,
    n_cols: usize,
    step_size: f64,
    max_iter: usize,
    tol: f64,
    out_b: *mut f64,
) -> i32 {
    if indptr.is_null()
        || indices.is_null()
        || inv_w.is_null()
        || y_hat.is_null()
        || out_b.is_null()
        || m == 0
        || n_b == 0
        || n_cols == 0
    {
        return -1;
    }
    let indptr_s = slice::from_raw_parts(indptr, m + 1);
    let nnz = indptr_s[m] as usize;
    let indices_s = slice::from_raw_parts(indices, nnz);
    let inv_w_s = slice::from_raw_parts(inv_w, m);
    let y_s = slice::from_raw_parts(y_hat, n_cols * m);
    let out_s = slice::from_raw_parts_mut(out_b, n_cols * n_b);

    out_s
        .par_chunks_mut(n_b)
        .enumerate()
        .for_each(|(col, x_out)| {
            let y_col = &y_s[col * m..(col + 1) * m];
            let mut x = vec![0.0_f64; n_b];
            let mut z = vec![0.0_f64; n_b];
            let mut x_next = vec![0.0_f64; n_b];
            let mut grad = vec![0.0_f64; n_b];
            let mut sb = vec![0.0_f64; m];

            // Warm start from max(0, bottom rows assumed at tail if present)
            let b_offset = m - n_b;
            for j in 0..n_b {
                let v = y_col[b_offset + j];
                let vp = if v > 0.0 { v } else { 0.0 };
                x[j] = vp;
                z[j] = vp;
            }

            let mut t_param = 1.0_f64;
            let mut init_scale = 1.0_f64;

            for it in 0..max_iter {
                grad.fill(0.0);
                // S z -> sb, then weighted residual -> S^T -> grad
                for r in 0..m {
                    let start = indptr_s[r] as usize;
                    let end = indptr_s[r + 1] as usize;
                    let mut sum = 0.0_f64;
                    for p in start..end {
                        sum += z[indices_s[p] as usize];
                    }
                    sb[r] = (sum - y_col[r]) * inv_w_s[r];
                }
                for r in 0..m {
                    let wr = sb[r];
                    let start = indptr_s[r] as usize;
                    let end = indptr_s[r + 1] as usize;
                    for p in start..end {
                        grad[indices_s[p] as usize] += wr;
                    }
                }

                if it == 0 {
                    let mut max_g = 1.0_f64;
                    for &g in &grad {
                        let ag = g.abs();
                        if ag > max_g {
                            max_g = ag;
                        }
                    }
                    init_scale = max_g;
                }

                let mut restart_dot = 0.0_f64;
                let mut pg_max = 0.0_f64;
                for j in 0..n_b {
                    let v = z[j] - step_size * grad[j];
                    let xn = if v > 0.0 { v } else { 0.0 };
                    let diff = xn - x[j];
                    restart_dot += (z[j] - xn) * diff;
                    let pg = (diff.abs()) / step_size;
                    if pg > pg_max {
                        pg_max = pg;
                    }
                    x_next[j] = xn;
                }

                if restart_dot > 0.0 {
                    t_param = 1.0;
                    z.copy_from_slice(&x_next);
                } else {
                    let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_param * t_param).sqrt());
                    let beta = (t_param - 1.0) / t_next;
                    for j in 0..n_b {
                        z[j] = x_next[j] + beta * (x_next[j] - x[j]);
                    }
                    t_param = t_next;
                }
                x.copy_from_slice(&x_next);

                if it % 10 == 9 && pg_max <= tol * init_scale {
                    break;
                }
            }
            x_out.copy_from_slice(&x);
        });
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn test_crps_dirac_and_analytical() {
        // Exact truth match -> CRPS == 0.0
        let y_true = [5.0_f64, 12.0_f64];
        let samples_exact = [5.0_f64, 5.0, 5.0, 12.0, 12.0, 12.0];
        let mut out = -1.0_f64;
        let rc =
            unsafe { rs_crps_empirical(y_true.as_ptr(), samples_exact.as_ptr(), 2, 3, &mut out) };
        assert_eq!(rc, 0);
        assert!(out.abs() < 1e-12);

        // Single item y=0, samples=[0, 2]:
        // term1 = (0 + 2)/2 = 1.0
        // term2 = (1/4) * ((-1)*0 + (1)*2) = 0.5 -> CRPS = 0.5
        let y0 = [0.0_f64];
        let s0 = [0.0_f64, 2.0];
        let rc2 = unsafe { rs_crps_empirical(y0.as_ptr(), s0.as_ptr(), 1, 2, &mut out) };
        assert_eq!(rc2, 0);
        assert!((out - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_crps_null_and_zero_dim_rejected() {
        let y = [1.0_f64];
        let s = [1.0_f64];
        let mut out = 0.0_f64;
        assert_eq!(
            unsafe { rs_crps_empirical(ptr::null(), s.as_ptr(), 1, 1, &mut out) },
            -1
        );
        assert_eq!(
            unsafe { rs_crps_empirical(y.as_ptr(), ptr::null(), 1, 1, &mut out) },
            -1
        );
        assert_eq!(
            unsafe { rs_crps_empirical(y.as_ptr(), s.as_ptr(), 0, 1, &mut out) },
            -1
        );
        assert_eq!(
            unsafe { rs_crps_empirical(y.as_ptr(), s.as_ptr(), 1, 0, &mut out) },
            -1
        );
    }

    #[test]
    fn test_newsvendor_exact_usd_and_negative_clamp() {
        // y=[10, 5, 0], q=[8, -2, 3] -> clamped q=[8, 0, 3]
        // stockout = 2 + 5 + 0 = 7; overstock = 0 + 0 + 3 = 3
        // cost = 7*45 + 3*10 = 315 + 30 = 345
        let y = [10.0_f64, 5.0, 0.0];
        let q = [8.0_f64, -2.0, 3.0];
        let (mut su, mut ou, mut tc) = (0.0_f64, 0.0_f64, 0.0_f64);
        let rc = unsafe {
            rs_newsvendor_cost(
                y.as_ptr(),
                q.as_ptr(),
                3,
                45.0,
                10.0,
                &mut su,
                &mut ou,
                &mut tc,
            )
        };
        assert_eq!(rc, 0);
        assert!((su - 7.0).abs() < 1e-12);
        assert!((ou - 3.0).abs() < 1e-12);
        assert!((tc - 345.0).abs() < 1e-12);

        assert_eq!(
            unsafe {
                rs_newsvendor_cost(
                    ptr::null(),
                    q.as_ptr(),
                    3,
                    45.0,
                    10.0,
                    &mut su,
                    &mut ou,
                    &mut tc,
                )
            },
            -1
        );
    }

    #[test]
    fn test_fista_diag_nonneg_coherence_and_null_guard() {
        // 6-series tree: Total=[0,1,2], Cat1=[0,1], Cat2=[2], Bottom=[0],[1],[2]
        let indptr: [i64; 7] = [0, 3, 5, 6, 7, 8, 9];
        let indices: [i64; 9] = [0, 1, 2, 0, 1, 2, 0, 1, 2];
        let inv_w: [f64; 6] = [1.0 / 3.0, 0.5, 1.0, 1.0, 1.0, 1.0];
        // Two columns with negative demand entries
        let y_hat: [f64; 12] = [
            4.0, 2.0, 1.0, -2.0, 3.0, 2.5, // col 0
            -3.0, -2.0, -1.0, -1.0, -4.0, 1.0, // col 1
        ];
        let mut out_b = [0.0_f64; 6];
        let rc = unsafe {
            rs_fista_diag_nonneg_batch(
                indptr.as_ptr(),
                indices.as_ptr(),
                6,
                3,
                inv_w.as_ptr(),
                y_hat.as_ptr(),
                2,
                0.25,
                500,
                1e-8,
                out_b.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        for &val in &out_b {
            assert!(val.is_finite() && val >= 0.0);
        }
        // Null pointer rejected
        let rc_err = unsafe {
            rs_fista_diag_nonneg_batch(
                ptr::null(),
                indices.as_ptr(),
                6,
                3,
                inv_w.as_ptr(),
                y_hat.as_ptr(),
                2,
                0.25,
                100,
                1e-6,
                out_b.as_mut_ptr(),
            )
        };
        assert_eq!(rc_err, -1);
    }
}
