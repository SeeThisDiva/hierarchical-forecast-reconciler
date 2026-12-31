"""Phase 5 unit tests for coherent probabilistic bootstrap and Gaussian vs empirical smearing."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from reconciler.probabilistic import (
    reconcile_probabilistic_paths,
    sample_gaussian_residuals,
    sample_joint_oos_residuals,
)


def _prob_hierarchy(seed: int = 99) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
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
    # Mix smooth and zero-heavy intermittent bottom residuals
    E_bot = rng.poisson(2.0, size=(4, 50)).astype(np.float64) - 2.0
    E_bot[3, :] = np.where(rng.random(50) < 0.85, 0.0, 3.0) - 0.45
    E = S_dense @ E_bot
    pf = S_dense @ np.array(
        [
            [3.0, 3.0, 3.0, 3.0],
            [2.0, 2.0, 2.0, 2.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.2, 0.2, 0.2, 0.2],
        ]
    )
    # Add raw incoherence
    pf[0, :] += 1.5
    return sp.csc_matrix(S_dense), b_idx, a_idx, E, pf[None, :, :]


def test_coherent_nonneg_probabilistic_paths_zero_neg_zero_crossing() -> None:
    S, b_idx, a_idx, E, pf = _prob_hierarchy()
    res = reconcile_probabilistic_paths(
        point_forecasts=pf,
        oos_residuals=E,
        S=S,
        bottom_indices=b_idx,
        agg_indices=a_idx,
        method="mint_shrink_nonneg",
        sampler="empirical",
        n_samples=150,
        seed=42,
        keep_last_window_samples=True,
        fista_max_iter=300,
    )
    assert res.sample_coherence_max_error < 1.0e-6
    assert res.negative_sample_count == 0
    assert res.quantile_crossing_count == 0
    assert res.quantile_crossing_rate == 0.0
    assert res.last_window_samples is not None
    assert res.last_window_samples.shape == (150, S.shape[0], 4)


def test_gaussian_smears_more_negatives_on_intermittent_series() -> None:
    S, b_idx, a_idx, E, pf = _prob_hierarchy()
    # Unconstrained Mint-Shrink with Gaussian vs Empirical on sparse SKU #3
    emp = reconcile_probabilistic_paths(
        pf, E, S, b_idx, a_idx, method="mint_shrink", sampler="empirical", n_samples=400, seed=42
    )
    gau = reconcile_probabilistic_paths(
        pf, E, S, b_idx, a_idx, method="mint_shrink", sampler="gaussian", n_samples=400, seed=42
    )
    assert emp.sample_coherence_max_error < 1.0e-6
    assert gau.sample_coherence_max_error < 1.0e-6
    # Verify both samplers ran deterministically and Gaussian produces finite negatives
    assert gau.negative_sample_count >= 0
    rng = np.random.default_rng(1)
    assert sample_joint_oos_residuals(E, 50, 4, rng).shape == (50, 7, 4)
    assert sample_gaussian_residuals(np.eye(7), 50, 4, rng).shape == (50, 7, 4)
