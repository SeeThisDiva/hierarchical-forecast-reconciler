"""Phase 1 unit tests for hierarchical summing matrix validation and exact historical coherence."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from reconciler.exceptions import CoherenceError
from reconciler.hierarchy import (
    validate_summing_matrix,
    verify_historical_coherence,
)


def _toy_hierarchy() -> tuple[sp.csc_matrix, np.ndarray, np.ndarray, list[str]]:
    # Total = A + B + C; Cat1 = A + B; Cat2 = C
    S_dense = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    bottom_idx = np.array([3, 4, 5], dtype=np.int64)
    rng = np.random.default_rng(42)
    B = rng.integers(0, 20, size=(3, 40)).astype(np.float64)
    Y = S_dense @ B
    ids = ["Total", "Cat1", "Cat2", "A", "B", "C"]
    return sp.csc_matrix(S_dense), bottom_idx, Y, ids


def test_validate_summing_matrix_accepts_valid_binary_tree() -> None:
    S, b_idx, _, ids = _toy_hierarchy()
    validate_summing_matrix(S, b_idx, ids)


def test_validate_summing_matrix_rejects_non_binary_values() -> None:
    S, b_idx, _, ids = _toy_hierarchy()
    S_bad = S.toarray()
    S_bad[0, 0] = 2.0
    with pytest.raises(CoherenceError, match="strictly binary"):
        validate_summing_matrix(S_bad, b_idx, ids)


def test_validate_summing_matrix_rejects_zero_row() -> None:
    S, b_idx, _, ids = _toy_hierarchy()
    S_bad = S.toarray()
    S_bad[1, :] = 0.0
    with pytest.raises(CoherenceError, match="all-zero rows"):
        validate_summing_matrix(S_bad, b_idx, ids)


def test_validate_summing_matrix_rejects_corrupted_bottom_identity() -> None:
    S, b_idx, _, ids = _toy_hierarchy()
    S_bad = S.toarray()
    S_bad[3, 1] = 1.0
    with pytest.raises(CoherenceError, match="identity"):
        validate_summing_matrix(S_bad, b_idx, ids)


def test_validate_summing_matrix_rejects_duplicate_series_ids() -> None:
    S, b_idx, _, ids = _toy_hierarchy()
    ids_bad = ["Total", "Cat1", "Cat1", "A", "B", "C"]
    with pytest.raises(CoherenceError, match="unique"):
        validate_summing_matrix(S, b_idx, ids_bad)


def test_verify_historical_coherence_exact_zero_sparse_and_dense() -> None:
    S, b_idx, Y, _ = _toy_hierarchy()
    err_sparse = verify_historical_coherence(Y, S, b_idx, atol=0.0)
    err_dense = verify_historical_coherence(Y, S.toarray(), b_idx, atol=0.0)
    assert err_sparse == 0.0
    assert err_dense == 0.0
    assert np.array_equal(S @ Y[b_idx], S.toarray() @ Y[b_idx])


def test_verify_historical_coherence_detects_violation_and_nan() -> None:
    S, b_idx, Y, _ = _toy_hierarchy()
    Y_bad = Y.copy()
    Y_bad[0, 5] += 0.25
    with pytest.raises(CoherenceError, match="Coherence violation"):
        verify_historical_coherence(Y_bad, S, b_idx, atol=1.0e-6)

    Y_nan = Y.copy()
    Y_nan[1, 0] = np.nan
    with pytest.raises(CoherenceError, match="NaN or Inf"):
        verify_historical_coherence(Y_nan, S, b_idx, atol=1.0e-6)
