"""Phase 1 unit tests for leak-free rolling temporal splits and residual separation."""

from __future__ import annotations

import numpy as np
import pytest

from reconciler.exceptions import ConfigurationError, TemporalLeakageError
from reconciler.hierarchy import assert_no_temporal_leakage, generate_rolling_windows


def test_generate_rolling_windows_strict_ordering_and_separation() -> None:
    dates = np.arange("2025-01-01", "2025-07-01", dtype="datetime64[D]")
    cal_wins, eval_wins = generate_rolling_windows(
        dates, horizon=7, n_eval_windows=6, n_cal_windows=6, min_train_size=28
    )
    assert len(cal_wins) == 6
    assert len(eval_wins) == 6

    all_cal_val = np.concatenate([w.val_dates for w in cal_wins])
    all_eval_val = np.concatenate([w.val_dates for w in eval_wins])
    assert np.max(all_cal_val) < np.min(all_eval_val)
    assert np.intersect1d(all_cal_val, all_eval_val).size == 0

    for w in cal_wins + eval_wins:
        assert w.horizon == 7
        assert np.max(w.train_dates) < np.min(w.val_dates)
        assert np.intersect1d(w.train_dates, w.val_dates).size == 0


def test_assert_no_temporal_leakage_catches_future_overlap() -> None:
    train = np.arange("2025-01-01", "2025-01-15", dtype="datetime64[D]")
    val_bad = np.arange("2025-01-14", "2025-01-21", dtype="datetime64[D]")
    with pytest.raises(TemporalLeakageError, match="Future leakage"):
        assert_no_temporal_leakage(train, val_bad)


def test_assert_no_temporal_leakage_catches_residual_leakage() -> None:
    train = np.arange("2025-01-01", "2025-01-15", dtype="datetime64[D]")
    val = np.arange("2025-01-15", "2025-01-22", dtype="datetime64[D]")
    res_bad = np.arange("2025-01-10", "2025-01-25", dtype="datetime64[D]")
    ev = np.arange("2025-01-22", "2025-01-29", dtype="datetime64[D]")
    with pytest.raises(TemporalLeakageError, match="Residual leakage"):
        assert_no_temporal_leakage(train, val, residual_dates=res_bad, eval_dates=ev)


def test_generate_rolling_windows_rejects_short_history_and_duplicates() -> None:
    short_dates = np.arange("2025-01-01", "2025-02-01", dtype="datetime64[D]")
    with pytest.raises(TemporalLeakageError, match="Insufficient history"):
        generate_rolling_windows(short_dates, horizon=7, n_eval_windows=6, n_cal_windows=6)

    dup_dates = np.array(["2025-01-01", "2025-01-02", "2025-01-02"], dtype="datetime64[D]")
    with pytest.raises(TemporalLeakageError, match="strictly increasing"):
        generate_rolling_windows(dup_dates, horizon=1, n_eval_windows=1, n_cal_windows=1, min_train_size=1)

    with pytest.raises(ConfigurationError):
        generate_rolling_windows(short_dates, horizon=0, n_eval_windows=1, n_cal_windows=1)
