"""Measurement primitives for the benchmark runner.

Timing uses ``time.perf_counter``. When torch+CUDA is importable and the
resolved device is CUDA, ``torch.cuda.synchronize()`` brackets each timed
call so asynchronous kernel launches are included — the method used is
recorded on every latency sample group.

Memory uses process RSS, *not* per-model allocations: psutil's
``Process.memory_info().rss`` when psutil is installed, otherwise
``resource.getrusage`` peak RSS (Unix only; a peak, not a delta). Deltas are
therefore noisy on shared processes and are labelled with their method —
GPU/unified-memory figures are never invented.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LatencyStats:
    """Summary of one model's timed ``encode`` calls."""

    samples: tuple[float, ...] = ()
    unit: str = "s"

    @property
    def count(self) -> int:
        return len(self.samples)

    @property
    def mean(self) -> float | None:
        return statistics.fmean(self.samples) if self.samples else None

    @property
    def median(self) -> float | None:
        return statistics.median(self.samples) if self.samples else None

    @property
    def std(self) -> float | None:
        return statistics.stdev(self.samples) if len(self.samples) > 1 else 0.0

    @property
    def min(self) -> float | None:
        return min(self.samples) if self.samples else None

    @property
    def max(self) -> float | None:
        return max(self.samples) if self.samples else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "unit": self.unit,
            "samples": list(self.samples),
            "mean": self.mean,
            "median": self.median,
            "std": self.std,
            "min": self.min,
            "max": self.max,
        }


@dataclass(frozen=True)
class MemorySample:
    """Process-memory observation; ``value_bytes`` may be None (unavailable)."""

    value_bytes: int | None
    method: str
    unit: str = "bytes"
    limitation: str | None = None

    @property
    def available(self) -> bool:
        return self.value_bytes is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "value_bytes": self.value_bytes,
            "method": self.method,
            "unit": self.unit,
            "available": self.available,
            "limitation": self.limitation,
        }


def _sync(device: str) -> None:
    """Synchronize the device before/after timing, when it is CUDA."""
    if not device.startswith("cuda"):
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_call(fn: Any, *, device: str = "cpu") -> tuple[Any, float]:
    """Run ``fn()`` and return ``(result, elapsed_seconds)``.

    CUDA streams are synchronized before and after so the measurement covers
    kernel completion, not just launch time.
    """
    _sync(device)
    start = time.perf_counter()
    try:
        result = fn()
    finally:
        _sync(device)
    return result, time.perf_counter() - start


def process_memory_bytes() -> tuple[int | None, str]:
    """Current process RSS in bytes, plus the measurement method used.

    Returns ``(None, method)`` when no measurement is possible (e.g. Windows
    without psutil). ``ru_maxrss`` is a *peak* watermark — it never decreases,
    so it cannot measure a per-model delta; prefer psutil when available.
    """
    try:
        import psutil  # type: ignore[import-not-found]

        return psutil.Process().memory_info().rss, "psutil.Process.memory_info().rss"
    except ImportError:
        pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports KiB.
        import sys

        scale = 1 if sys.platform == "darwin" else 1024
        return int(ru) * scale, "resource.getrusage(RUSAGE_SELF).ru_maxrss (peak watermark)"
    except (ImportError, AttributeError):
        return None, "unavailable"


def summarize(samples: list[float] | tuple[float, ...]) -> LatencyStats:
    return LatencyStats(samples=tuple(samples))


def memory_delta(before: int | None, after: int | None, method: str) -> MemorySample:
    """RSS delta between two observations; unavailable inputs stay unavailable."""
    if before is None or after is None:
        return MemorySample(None, method, limitation="process RSS not measurable")
    limitation = (
        "process-wide RSS delta, not an isolated per-model allocation; "
        "ru_maxrss is a non-decreasing peak watermark"
        if "ru_maxrss" in method
        else "process-wide RSS delta, not an isolated per-model allocation"
    )
    return MemorySample(after - before, method, limitation=limitation)


def environment_info() -> dict[str, Any]:
    """Reproducibility context: versions, platform, CPU count, torch if present."""
    import importlib.metadata
    import os
    import platform

    def _ver(pkg: str) -> str | None:
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "obrian_version": _ver("obrian"),
        "numpy_version": _ver("numpy"),
        "torch_version": _ver("torch"),
        "psutil_available": _psutil_available(),
    }


def _psutil_available() -> bool:
    try:
        import psutil  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class Progress:
    """Simple progress reporter used by ``Benchmark.run``."""

    current: int = 0
    total: int = 0
    model: str | None = None
    phase: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)

    def emit(self, phase: str, **extra: Any) -> None:
        self.events.append({"phase": phase, "model": self.model, **extra})
