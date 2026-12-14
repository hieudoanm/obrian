"""Typed benchmark configuration.

Validation happens at construction; ``to_dict``/``from_dict`` give a stable
JSON-serialisable record of the *effective* configuration stored inside every
``BenchmarkResult`` for reproducibility.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from obrian.benchmark.exceptions import BenchmarkConfigError

ExecutionMode = Literal["sequential"]  # parallel benchmarking is not implemented


class BenchmarkConfig(BaseModel):
    """Controls one benchmark experiment.

    ``device`` is forwarded to ``runtime.load`` — ``"auto"`` resolves through
    the runtime's normal device detection. ``warmup_runs`` executions are
    timed separately and excluded from latency statistics.
    ``measured_runs`` is the number of timed ``encode`` calls per model.
    ``retain_outputs`` keeps the last output arrays in the result (needed for
    embedding inspection); disable for large outputs.
    ``measure_memory`` records process-RSS deltas — see
    :mod:`obrian.benchmark.measurements` for method/limitations.
    ``continue_on_error=False`` aborts the whole run on the first model
    failure instead of recording it and moving on.
    ``strict_compatibility=True`` also skips models whose compatibility is
    ``"unknown"`` (default runs them and flags the uncertainty).
    """

    device: str = "auto"
    warmup_runs: int = Field(default=1, ge=0)
    measured_runs: int = Field(default=3, ge=1)
    execution: ExecutionMode = "sequential"
    retain_outputs: bool = True
    measure_memory: bool = True
    measure_latency: bool = True
    measure_load_time: bool = True
    random_seed: int | None = None
    continue_on_error: bool = True
    strict_compatibility: bool = False
    inference_params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("device")
    @classmethod
    def _device_nonempty(cls, v: str) -> str:
        if not v or not v.strip():
            raise BenchmarkConfigError("device must be a non-empty string.")
        return v.strip()

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkConfig:
        try:
            return cls.model_validate(data)
        except Exception as e:
            raise BenchmarkConfigError(f"Invalid benchmark config: {e}") from e
