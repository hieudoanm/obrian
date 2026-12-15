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

from obrian.benchmark.bench import LeaderboardRunner
from obrian.benchmark.config import BenchmarkConfig
from obrian.benchmark.exceptions import BenchmarkCancelled, BenchmarkConfigError, BenchmarkError
from obrian.benchmark.leaderboard import Leaderboard, ModelTaskResult
from obrian.benchmark.measurements import (
    LatencyStats,
    MemorySample,
    environment_info,
    summarize,
)
from obrian.benchmark.results import BenchmarkModelResult, BenchmarkResult, inspect_output
from obrian.benchmark.runner import Benchmark
from obrian.benchmark.tasks import BenchSample, BenchTask, ensure_tasks, get_task, list_tasks

__all__ = [
    "Benchmark",
    "BenchSample",
    "BenchTask",
    "Leaderboard",
    "LeaderboardRunner",
    "ModelTaskResult",
    "ensure_tasks",
    "get_task",
    "list_tasks",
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
