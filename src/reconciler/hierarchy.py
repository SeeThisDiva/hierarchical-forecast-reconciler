"""Phase 1: Hierarchy construction, summing matrix validation, and leak-free temporal splits."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp

from reconciler.exceptions import CoherenceError, ConfigurationError, TemporalLeakageError


@dataclass(frozen=True)
class TemporalWindow:
    """Strictly ordered rolling-origin train/validation window."""

    window_id: int
    role: str  # "calibration" or "evaluation"
    train_start_idx: int
    train_end_idx: int  # exclusive
    val_start_idx: int
    val_end_idx: int  # exclusive
    train_dates: np.ndarray
    val_dates: np.ndarray

    @property
    def horizon(self) -> int:
        return self.val_end_idx - self.val_start_idx

    @property
    def cutoff_date(self) -> Any:
        return self.train_dates[-1]


@dataclass
class HierarchyData:
    """Unified hierarchical time-series container backed by sparse summing matrix S."""

    name: str
    S_sparse: sp.csc_matrix
    series_ids: list[str]
    bottom_ids: list[str]
    bottom_indices: np.ndarray
    agg_indices: np.ndarray
    tags: dict[str, np.ndarray]
    dates: np.ndarray
    Y: np.ndarray  # shape (m, T), float64
    exog_df: pl.DataFrame | None = None
    _S_dense_cache: np.ndarray | None = None

    @property
    def m(self) -> int:
        return int(self.S_sparse.shape[0])

    @property
    def n_bottom(self) -> int:
        return int(self.S_sparse.shape[1])

    @property
    def n_agg(self) -> int:
        return int(self.agg_indices.size)

    @property
    def n_periods(self) -> int:
        return int(self.Y.shape[1])

    @property
    def S_dense(self) -> np.ndarray:
        if self._S_dense_cache is None:
            if self.m > 7500:
                raise MemoryError(
                    f"Refusing to materialize dense S of shape ({self.m}, {self.n_bottom}). "
                    "Use S_sparse directly."
                )
            self._S_dense_cache = np.asarray(self.S_sparse.toarray(), dtype=np.float64)
        return self._S_dense_cache

    @property
    def Y_df(self) -> pl.DataFrame:
        """Build long-format Polars DataFrame (unique_id, ds, y) on demand."""
        m, t = self.Y.shape
        ids = np.repeat(np.asarray(self.series_ids, dtype=object), t)
        ds = np.tile(self.dates, m)
        vals = self.Y.reshape(-1)
        return pl.DataFrame({"unique_id": ids, "ds": ds, "y": vals})

    def level_sizes(self) -> dict[str, int]:
        return {level: int(idx.size) for level, idx in self.tags.items()}


def validate_summing_matrix(
    S: sp.spmatrix | np.ndarray,
    bottom_indices: np.ndarray,
    series_ids: Sequence[str] | None = None,
) -> None:
    """Validate structural invariants of a binary hierarchical summing matrix S."""
    S_csc = sp.csc_matrix(S) if sp.issparse(S) else sp.csc_matrix(np.asarray(S, dtype=np.float64))
    m, n_b = S_csc.shape
    if m < n_b or n_b <= 0:
        raise CoherenceError(f"Invalid summing matrix shape ({m}, {n_b}): require m >= n_b > 0.")

    if not np.all(np.isfinite(S_csc.data)):
        raise CoherenceError("Summing matrix S contains non-finite values.")

    if S_csc.data.size > 0 and not np.all((S_csc.data == 0.0) | (S_csc.data == 1.0)):
        raise CoherenceError("Summing matrix S must be strictly binary ({0, 1}).")

    row_sums = np.asarray(S_csc.sum(axis=1)).ravel()
    if np.any(row_sums <= 0.0):
        zero_rows = np.where(row_sums <= 0.0)[0].tolist()
        raise CoherenceError(f"Summing matrix S contains all-zero rows: {zero_rows[:10]}.")

    b_idx = np.asarray(bottom_indices, dtype=np.int64)
    if b_idx.ndim != 1 or b_idx.size != n_b:
        raise CoherenceError(
            f"bottom_indices length ({b_idx.size}) must equal n_bottom ({n_b})."
        )
    if np.any(b_idx < 0) or np.any(b_idx >= m):
        raise CoherenceError("bottom_indices contains out-of-range row indices.")
    if np.unique(b_idx).size != n_b:
        raise CoherenceError("bottom_indices must contain unique row indices.")

    bottom_block = S_csc[b_idx, :].tocoo()
    expected = np.arange(n_b, dtype=np.int64)
    is_identity = (
        bottom_block.nnz == n_b
        and np.array_equal(
            np.sort(bottom_block.row * n_b + bottom_block.col),
            expected * n_b + expected,
        )
        and np.all(bottom_block.data == 1.0)
    )
    if not is_identity:
        raise CoherenceError("Bottom submatrix S[bottom_indices, :] must equal identity I_{n_b}.")

    if series_ids is not None:
        if len(series_ids) != m:
            raise CoherenceError(f"series_ids length ({len(series_ids)}) must equal m ({m}).")
        if len(set(series_ids)) != m:
            raise CoherenceError("series_ids must be strictly unique.")


def verify_historical_coherence(
    Y: np.ndarray,
    S: sp.spmatrix | np.ndarray,
    bottom_indices: np.ndarray,
    atol: float = 1.0e-10,
) -> float:
    """Verify ||Y - S @ Y[bottom_indices]||_inf <= atol and return max absolute error."""
    arr = np.asarray(Y, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise CoherenceError("Target matrix Y contains NaN or Inf values.")

    if arr.ndim == 1:
        b = arr[bottom_indices]
        recon = S @ b
    elif arr.ndim == 2:
        b = arr[bottom_indices, :]
        recon = S @ b
    elif arr.ndim == 3:
        # (n_windows, m, h)
        b = arr[:, bottom_indices, :]
        s_mat = sp.csc_matrix(S).toarray() if sp.issparse(S) else np.asarray(S, dtype=np.float64)
        recon = np.einsum("ij,wjt->wit", s_mat, b)
    else:
        raise CoherenceError(f"Unsupported array ndim={arr.ndim} for coherence check.")

    err = float(np.max(np.abs(arr - recon)))
    if not np.isfinite(err) or err > atol:
        raise CoherenceError(
            f"Coherence violation: ||Y - S @ B||_inf = {err:.3e} exceeds atol={atol:.3e}."
        )
    return err


def assert_no_temporal_leakage(
    train_dates: np.ndarray,
    val_dates: np.ndarray,
    residual_dates: np.ndarray | None = None,
    eval_dates: np.ndarray | None = None,
) -> None:
    """Assert strict monotonic separation between train, validation, calibration, and eval dates."""
    tr = np.asarray(train_dates)
    va = np.asarray(val_dates)
    if tr.size == 0 or va.size == 0:
        raise TemporalLeakageError("train_dates and val_dates must be non-empty.")

    if np.any(tr[1:] < tr[:-1]):
        raise TemporalLeakageError("train_dates are not monotonically sorted.")
    if np.any(va[1:] < va[:-1]):
        raise TemporalLeakageError("val_dates are not monotonically sorted.")

    if np.max(tr) >= np.min(va):
        raise TemporalLeakageError(
            f"Future leakage detected: max(train_dates)={np.max(tr)} >= min(val_dates)={np.min(va)}."
        )
    if np.intersect1d(tr, va).size > 0:
        raise TemporalLeakageError("Overlapping timestamps detected between train and validation.")

    if residual_dates is not None and eval_dates is not None:
        res = np.asarray(residual_dates)
        ev = np.asarray(eval_dates)
        if res.size == 0 or ev.size == 0:
            raise TemporalLeakageError("residual_dates and eval_dates must be non-empty.")
        if np.max(res) >= np.min(ev):
            raise TemporalLeakageError(
                "Residual leakage detected: "
                f"max(residual_dates)={np.max(res)} >= min(eval_dates)={np.min(ev)}."
            )
        if np.intersect1d(res, ev).size > 0:
            raise TemporalLeakageError("Overlapping timestamps between residuals and evaluation.")


def generate_rolling_windows(
    dates: np.ndarray,
    horizon: int,
    n_eval_windows: int,
    n_cal_windows: int = 6,
    min_train_size: int = 28,
) -> tuple[list[TemporalWindow], list[TemporalWindow]]:
    """Generate non-overlapping calibration and evaluation rolling-origin windows.

    Every calibration validation date strictly precedes every evaluation validation date,
    guaranteeing zero residual leakage when estimating covariance W.
    """
    d = np.asarray(dates)
    if d.ndim != 1 or d.size == 0:
        raise TemporalLeakageError("dates must be a non-empty 1D array.")
    if np.any(d[1:] <= d[:-1]):
        raise TemporalLeakageError("dates must be strictly increasing with no duplicates.")
    if horizon <= 0 or n_eval_windows <= 0 or n_cal_windows <= 0:
        raise ConfigurationError("horizon, n_eval_windows, and n_cal_windows must be positive.")

    total_val = (n_cal_windows + n_eval_windows) * horizon
    t_len = int(d.size)
    if t_len < min_train_size + total_val:
        raise TemporalLeakageError(
            f"Insufficient history length T={t_len}: need at least "
            f"{min_train_size + total_val} (min_train={min_train_size}, "
            f"cal={n_cal_windows}*{horizon}, eval={n_eval_windows}*{horizon})."
        )

    first_val_start = t_len - total_val
    cal_windows: list[TemporalWindow] = []
    eval_windows: list[TemporalWindow] = []

    for i in range(n_cal_windows):
        v_start = first_val_start + i * horizon
        v_end = v_start + horizon
        tr_dates = d[:v_start]
        va_dates = d[v_start:v_end]
        assert_no_temporal_leakage(tr_dates, va_dates)
        cal_windows.append(
            TemporalWindow(
                window_id=i,
                role="calibration",
                train_start_idx=0,
                train_end_idx=v_start,
                val_start_idx=v_start,
                val_end_idx=v_end,
                train_dates=tr_dates,
                val_dates=va_dates,
            )
        )

    for j in range(n_eval_windows):
        v_start = first_val_start + (n_cal_windows + j) * horizon
        v_end = v_start + horizon
        tr_dates = d[:v_start]
        va_dates = d[v_start:v_end]
        assert_no_temporal_leakage(tr_dates, va_dates)
        eval_windows.append(
            TemporalWindow(
                window_id=n_cal_windows + j,
                role="evaluation",
                train_start_idx=0,
                train_end_idx=v_start,
                val_start_idx=v_start,
                val_end_idx=v_end,
                train_dates=tr_dates,
                val_dates=va_dates,
            )
        )

    all_cal_val = np.concatenate([w.val_dates for w in cal_windows])
    all_eval_val = np.concatenate([w.val_dates for w in eval_windows])
    assert_no_temporal_leakage(
        cal_windows[-1].train_dates,
        cal_windows[-1].val_dates,
        residual_dates=all_cal_val,
        eval_dates=all_eval_val,
    )
    return cal_windows, eval_windows


def load_wiki2(data_dir: str | Path = "data/raw/wiki2") -> HierarchyData:
    """Load the Wiki2 hierarchical dataset via datasetsforecast and validate coherence."""
    from datasetsforecast.hierarchical import HierarchicalData as DatasetsHierarchicalData

    target_dir = Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    y_pdf, s_pdf, tags_raw = DatasetsHierarchicalData.load(directory=str(target_dir), group="Wiki2")

    series_ids = [str(uid) for uid in s_pdf.index.tolist()]
    bottom_ids = [str(col) for col in s_pdf.columns.tolist()]
    id_to_idx = {sid: i for i, sid in enumerate(series_ids)}
    bottom_indices = np.asarray([id_to_idx[bid] for bid in bottom_ids], dtype=np.int64)
    bottom_set = set(bottom_indices.tolist())
    agg_indices = np.asarray([i for i in range(len(series_ids)) if i not in bottom_set], dtype=np.int64)

    S_dense = s_pdf.to_numpy(dtype=np.float64, copy=True)
    S_sparse = sp.csc_matrix(S_dense)
    validate_summing_matrix(S_sparse, bottom_indices, series_ids)

    y_pdf = y_pdf.copy()
    y_pdf["unique_id"] = y_pdf["unique_id"].astype(str)
    pivot = y_pdf.pivot(index="unique_id", columns="ds", values="y").loc[series_ids]
    pivot = pivot.sort_index(axis=1)
    dates = pivot.columns.to_numpy()
    Y = pivot.to_numpy(dtype=np.float64, copy=True)

    if np.isnan(Y).any():
        raise CoherenceError("Wiki2 contains missing values after pivoting.")

    # Verify raw historical coherence (exact 0.0 on Wiki2).
    verify_historical_coherence(Y, S_sparse, bottom_indices, atol=1.0e-10)

    tags: dict[str, np.ndarray] = {}
    for level_name, uid_list in tags_raw.items():
        tags[str(level_name)] = np.asarray([id_to_idx[str(u)] for u in uid_list], dtype=np.int64)

    return HierarchyData(
        name="Wiki2",
        S_sparse=S_sparse,
        series_ids=series_ids,
        bottom_ids=bottom_ids,
        bottom_indices=bottom_indices,
        agg_indices=agg_indices,
        tags=tags,
        dates=dates,
        Y=Y,
        exog_df=None,
        _S_dense_cache=S_dense,
    )


def _locate_m5_csv(raw_dir: Path, candidates: Sequence[str]) -> Path:
    for name in candidates:
        direct = raw_dir / name
        if direct.exists():
            return direct
    # Check nested extraction dirs created by datasetsforecast.m5.M5.download
    for name in candidates:
        matches = list(raw_dir.rglob(name))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Could not locate any of {candidates} under {raw_dir}. "
        "Download M5 files via datasetsforecast.m5.M5.download or Zenodo record 12636070."
    )


def load_m5_hierarchy(
    raw_dir: str | Path = "data/raw/m5",
    processed_dir: str | Path = "data/processed/m5",
    stores: Sequence[str] = ("CA_1",),
    min_days_tail: int | None = None,
) -> HierarchyData:
    """Lazily scan M5 CSVs with Polars, cache typed Parquet, and construct exact summing matrix S.

    Uses ``pl.scan_csv`` so the full wide M5 CSV is never loaded into Pandas.
    """
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    stores_tuple = tuple(sorted(str(s) for s in stores))
    if not stores_tuple:
        raise ConfigurationError("stores must be non-empty.")

    cache_key = "_".join(stores_tuple)
    sales_parquet = proc_path / f"sales_{cache_key}.parquet"
    calendar_parquet = proc_path / "calendar.parquet"

    if not sales_parquet.exists():
        sales_csv = _locate_m5_csv(
            raw_path, ["sales_train_validation.csv", "sales_train_evaluation.csv"]
        )
        lf = pl.scan_csv(sales_csv)
        schema_names = lf.collect_schema().names()
        day_cols = [c for c in schema_names if c.startswith("d_")]
        meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
        cast_exprs = [pl.col(c).cast(pl.Float32) for c in day_cols]
        filtered = (
            lf.filter(pl.col("store_id").is_in(list(stores_tuple)))
            .select([*meta_cols, *cast_exprs])
            .sort(["store_id", "cat_id", "dept_id", "item_id", "id"])
        )
        filtered.sink_parquet(sales_parquet, compression="snappy")

    if not calendar_parquet.exists():
        cal_csv = _locate_m5_csv(raw_path, ["calendar.csv"])
        cal_lf = pl.scan_csv(cal_csv).select(
            [
                pl.col("d").cast(pl.String),
                pl.col("date").str.strptime(pl.Date, "%Y-%m-%d").alias("ds"),
                pl.col("wday").cast(pl.Int8),
                pl.col("month").cast(pl.Int8),
                pl.col("year").cast(pl.Int16),
                pl.col("wm_yr_wk").cast(pl.Int32),
                pl.col("event_name_1").is_not_null().cast(pl.Int8).alias("has_event_1"),
                pl.col("event_name_2").is_not_null().cast(pl.Int8).alias("has_event_2"),
                pl.col("snap_CA").cast(pl.Int8),
                pl.col("snap_TX").cast(pl.Int8),
                pl.col("snap_WI").cast(pl.Int8),
            ]
        )
        cal_lf.sink_parquet(calendar_parquet, compression="snappy")

    sales_df = pl.read_parquet(sales_parquet)
    if sales_df.is_empty():
        raise ConfigurationError(f"No M5 rows found for stores={stores_tuple}.")

    day_cols = [c for c in sales_df.columns if c.startswith("d_")]
    if min_days_tail is not None and 0 < min_days_tail < len(day_cols):
        day_cols = day_cols[-min_days_tail:]

    cal_df = pl.read_parquet(calendar_parquet).filter(pl.col("d").is_in(day_cols))
    # Preserve exact day_cols chronological order
    order_df = pl.DataFrame({"d": day_cols, "_order": np.arange(len(day_cols), dtype=np.int32)})
    cal_df = cal_df.join(order_df, on="d", how="inner").sort("_order").drop("_order")
    dates = cal_df["ds"].to_numpy().astype("datetime64[D]")

    n_b = sales_df.height
    bottom_vals = sales_df.select(day_cols).to_numpy().astype(np.float64, copy=False)
    bottom_ids = sales_df["id"].to_list()
    cat_arr = sales_df["cat_id"].to_numpy()
    dept_arr = sales_df["dept_id"].to_numpy()
    store_arr = sales_df["store_id"].to_numpy()

    # Build strictly unique hierarchical nodes (no duplicate rows when len(stores)==1)
    rows: list[int] = []
    cols: list[int] = []
    agg_ids: list[str] = []
    tags_map: dict[str, list[int]] = {
        "Total": [],
        "Store": [],
        "Category": [],
        "Department": [],
    }
    if len(stores_tuple) > 1:
        tags_map["Store/Category"] = []
        tags_map["Store/Department"] = []

    row_cursor = 0
    all_bottom_cols = np.arange(n_b, dtype=np.int64)

    # Total
    agg_ids.append("Total")
    rows.extend([row_cursor] * n_b)
    cols.extend(all_bottom_cols.tolist())
    tags_map["Total"].append(row_cursor)
    if len(stores_tuple) == 1:
        # Alias Store tag to Total row without duplicating row in S
        tags_map["Store"].append(row_cursor)
    row_cursor += 1

    # Store (only distinct rows if > 1 store)
    if len(stores_tuple) > 1:
        for st in stores_tuple:
            mask_idx = np.where(store_arr == st)[0]
            agg_ids.append(f"Store/{st}")
            rows.extend([row_cursor] * mask_idx.size)
            cols.extend(mask_idx.tolist())
            tags_map["Store"].append(row_cursor)
            row_cursor += 1

    # Category
    for cat in sorted(np.unique(cat_arr).tolist()):
        mask_idx = np.where(cat_arr == cat)[0]
        agg_ids.append(f"Category/{cat}")
        rows.extend([row_cursor] * mask_idx.size)
        cols.extend(mask_idx.tolist())
        tags_map["Category"].append(row_cursor)
        row_cursor += 1

    # Department
    for dept in sorted(np.unique(dept_arr).tolist()):
        mask_idx = np.where(dept_arr == dept)[0]
        agg_ids.append(f"Department/{dept}")
        rows.extend([row_cursor] * mask_idx.size)
        cols.extend(mask_idx.tolist())
        tags_map["Department"].append(row_cursor)
        row_cursor += 1

    # Store/Category and Store/Department for multi-store hierarchies
    if len(stores_tuple) > 1:
        for st in stores_tuple:
            for cat in sorted(np.unique(cat_arr).tolist()):
                mask_idx = np.where((store_arr == st) & (cat_arr == cat))[0]
                if mask_idx.size > 0:
                    agg_ids.append(f"StoreCat/{st}/{cat}")
                    rows.extend([row_cursor] * mask_idx.size)
                    cols.extend(mask_idx.tolist())
                    tags_map["Store/Category"].append(row_cursor)
                    row_cursor += 1
        for st in stores_tuple:
            for dept in sorted(np.unique(dept_arr).tolist()):
                mask_idx = np.where((store_arr == st) & (dept_arr == dept))[0]
                if mask_idx.size > 0:
                    agg_ids.append(f"StoreDept/{st}/{dept}")
                    rows.extend([row_cursor] * mask_idx.size)
                    cols.extend(mask_idx.tolist())
                    tags_map["Store/Department"].append(row_cursor)
                    row_cursor += 1

    n_agg = row_cursor
    # Bottom identity block appended after aggregate rows
    rows.extend((n_agg + all_bottom_cols).tolist())
    cols.extend(all_bottom_cols.tolist())

    m = n_agg + n_b
    data = np.ones(len(rows), dtype=np.float64)
    S_sparse = sp.csc_matrix((data, (rows, cols)), shape=(m, n_b))

    series_ids = agg_ids + bottom_ids
    bottom_indices = np.arange(n_agg, m, dtype=np.int64)
    agg_indices = np.arange(0, n_agg, dtype=np.int64)
    tags_map["Bottom SKU"] = bottom_indices.tolist()

    validate_summing_matrix(S_sparse, bottom_indices, series_ids)

    # Exact bottom-up aggregation guarantees ||Y - S @ B||_inf == 0
    agg_vals = np.asarray(S_sparse[:n_agg, :] @ bottom_vals, dtype=np.float64)
    Y = np.vstack([agg_vals, bottom_vals])
    verify_historical_coherence(Y, S_sparse, bottom_indices, atol=1.0e-10)

    tags = {k: np.asarray(v, dtype=np.int64) for k, v in tags_map.items()}
    name = "M5_" + "+".join(stores_tuple)

    return HierarchyData(
        name=name,
        S_sparse=S_sparse,
        series_ids=series_ids,
        bottom_ids=bottom_ids,
        bottom_indices=bottom_indices,
        agg_indices=agg_indices,
        tags=tags,
        dates=dates,
        Y=Y,
        exog_df=cal_df,
    )
