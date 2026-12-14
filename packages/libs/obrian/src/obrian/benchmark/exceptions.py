"""Benchmark-specific errors.

Kept inside the benchmark package so the core exception hierarchy in
``obrian.core.exceptions`` stays untouched; all errors still derive from
``OpenBrainError``.
"""

from __future__ import annotations

from obrian.core.exceptions import OpenBrainError


class BenchmarkError(OpenBrainError):
    """Base class for benchmark configuration/execution failures."""


class BenchmarkConfigError(BenchmarkError):
    """Invalid BenchmarkConfig values."""


class BenchmarkCancelled(BenchmarkError):
    """The benchmark was cancelled via ``Benchmark.cancel()``."""
