"""OBrian Benchmark Lab: reproducible multi-model benchmarking.

Orchestrates the existing runtime — it never implements model logic.
Quick start::

    from obrian.benchmark import Benchmark, BenchmarkConfig

    benchmark = Benchmark(
        runtime=runtime,
        recording=rec,
        models=["model-a", "model-b"],
        config=BenchmarkConfig(device="cpu", warmup_runs=1, measured_runs=3),
    )
    results = benchmark.run()
    results.summary()
    results.save("benchmark.obrian")
"""

from obrian.benchmark.config import BenchmarkConfig
from obrian.benchmark.exceptions import BenchmarkCancelled, BenchmarkConfigError, BenchmarkError
from obrian.benchmark.measurements import (
    LatencyStats,
    MemorySample,
    environment_info,
    summarize,
)
from obrian.benchmark.results import BenchmarkModelResult, BenchmarkResult, inspect_output
from obrian.benchmark.runner import Benchmark

__all__ = [
    "Benchmark",
    "BenchmarkConfig",
    "BenchmarkError",
    "BenchmarkConfigError",
    "BenchmarkCancelled",
    "BenchmarkResult",
    "BenchmarkModelResult",
    "LatencyStats",
    "MemorySample",
    "inspect_output",
    "summarize",
    "environment_info",
]
