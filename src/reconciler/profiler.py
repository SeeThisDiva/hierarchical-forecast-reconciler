"""Hardware metadata, peak-RSS memory profiling, latency benchmarking, and condition numbers."""

from __future__ import annotations

import gc
import json
import math
import os
import platform
import threading
import time
import warnings
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import psutil
import scipy
import scipy.linalg

T = TypeVar("T")


@dataclass(frozen=True)
class HardwareMetadata:
    cpu_model: str
    physical_cores: int | None
    logical_cores: int | None
    total_ram_gb: float
    os_platform: str
    python_version: str
    numpy_version: str
    scipy_version: str


@dataclass
class ProfileResult:
    name: str
    elapsed_ms: float
    start_ram_mb: float
    end_ram_mb: float
    peak_ram_mb: float
    max_ram_gb_limit: float


def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB."""
    return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)


def get_hardware_metadata() -> HardwareMetadata:
    """Collect reproducible host hardware and runtime metadata."""
    vm = psutil.virtual_memory()
    cpu_model = platform.processor() or platform.machine() or "unknown"
    return HardwareMetadata(
        cpu_model=cpu_model,
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(logical=True),
        total_ram_gb=round(float(vm.total) / (1024.0**3), 2),
        os_platform=f"{platform.system()} {platform.release()}",
        python_version=platform.python_version(),
        numpy_version=np.__version__,
        scipy_version=scipy.__version__,
    )


class _PeakMemorySampler:
    """Background RSS sampler to capture intra-block peak memory usage."""

    def __init__(self, interval_s: float = 0.02) -> None:
        self._interval_s = interval_s
        self._stop_event = threading.Event()
        self._proc = psutil.Process(os.getpid())
        self.peak_mb = get_process_rss_mb()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                rss_mb = float(self._proc.memory_info().rss) / (1024.0 * 1024.0)
                if rss_mb > self.peak_mb:
                    self.peak_mb = rss_mb
            except psutil.Error:
                break
            self._stop_event.wait(self._interval_s)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> float:
        self._stop_event.set()
        self._thread.join(timeout=1.0)
        final_mb = get_process_rss_mb()
        if final_mb > self.peak_mb:
            self.peak_mb = final_mb
        return self.peak_mb


@contextmanager
def profile_block(
    name: str,
    max_ram_gb: float = 6.0,
    warn_on_limit: bool = True,
) -> Generator[ProfileResult, None, None]:
    """Measure wall-clock milliseconds and peak RSS MiB for a code block."""
    gc.collect()
    start_ram = get_process_rss_mb()
    sampler = _PeakMemorySampler()
    result = ProfileResult(
        name=name,
        elapsed_ms=0.0,
        start_ram_mb=round(start_ram, 2),
        end_ram_mb=round(start_ram, 2),
        peak_ram_mb=round(start_ram, 2),
        max_ram_gb_limit=max_ram_gb,
    )
    t0 = time.perf_counter()
    sampler.start()
    try:
        yield result
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_mb = sampler.stop()
        end_mb = get_process_rss_mb()
        result.elapsed_ms = round(elapsed_ms, 3)
        result.end_ram_mb = round(end_mb, 2)
        result.peak_ram_mb = round(peak_mb, 2)
        if warn_on_limit and peak_mb > max_ram_gb * 1024.0:
            warnings.warn(
                f"Block '{name}' reached peak RSS {peak_mb:.1f} MB "
                f"(limit {max_ram_gb * 1024.0:.1f} MB).",
                RuntimeWarning,
                stacklevel=2,
            )


def benchmark_latency(
    fn: Callable[[], T],
    n_runs: int = 5,
    warmup_runs: int = 1,
) -> dict[str, Any]:
    """Benchmark wall-clock latency percentiles (ms) and peak RSS (MB)."""
    if n_runs <= 0:
        raise ValueError(f"n_runs must be positive, got {n_runs}.")
    for _ in range(max(warmup_runs, 0)):
        fn()

    timings: list[float] = []
    peak_ram_mb = get_process_rss_mb()
    sampler = _PeakMemorySampler()
    sampler.start()
    try:
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn()
            timings.append((time.perf_counter() - t0) * 1000.0)
    finally:
        peak_ram_mb = sampler.stop()

    arr = np.asarray(timings, dtype=np.float64)
    return {
        "n_runs": n_runs,
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "peak_ram_mb": round(peak_ram_mb, 2),
    }


def matrix_condition_number(W: np.ndarray, symmetric: bool = True) -> float:
    """Compute matrix 2-norm condition number safely without failing on singularity.

    For symmetric covariance matrices, uses ``scipy.linalg.eigvalsh`` and returns
    ``float('inf')`` when the minimum eigenvalue is non-positive or the ratio overflows.
    """
    arr = np.asarray(W, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got shape {arr.shape}.")
    if arr.shape[0] == 0:
        return 0.0
    if not np.all(np.isfinite(arr)):
        return float("inf")

    if symmetric:
        sym = 0.5 * (arr + arr.T)
        eigvals = scipy.linalg.eigvalsh(sym)
        lam_min = float(eigvals[0])
        lam_max = float(eigvals[-1])
        if lam_min <= 0.0 or lam_max <= 0.0:
            return float("inf")
        cond = lam_max / lam_min
        return cond if math.isfinite(cond) else float("inf")

    svals = scipy.linalg.svdvals(arr)
    s_min = float(svals[-1])
    s_max = float(svals[0])
    if s_min <= 0.0:
        return float("inf")
    cond = s_max / s_min
    return cond if math.isfinite(cond) else float("inf")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else str(val)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, (np.floating,)):
        return _sanitize_for_json(float(obj))
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def save_phase_metrics(
    phase_num: int,
    payload: dict[str, Any],
    reports_dir: str | Path = "reports",
) -> Path:
    """Persist structured phase metrics + hardware metadata as deterministic JSON."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"metrics_phase_{phase_num}.json"
    envelope = {
        "phase": phase_num,
        "hardware": asdict(get_hardware_metadata()),
        "metrics": payload,
    }
    clean = _sanitize_for_json(envelope)
    out_path.write_text(json.dumps(clean, indent=2, default=_json_default), encoding="utf-8")
    return out_path
