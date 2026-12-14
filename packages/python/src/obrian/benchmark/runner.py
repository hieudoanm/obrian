"""``Benchmark``: orchestrate existing runtime/inference for fair comparison.

The benchmark never implements model logic itself. For each requested model
it:

1. resolves the manifest and runs ``inspect_compatibility`` *before* loading;
2. loads the model through ``runtime.load`` (timed separately);
3. runs ``warmup_runs`` untimed ``encode`` calls, then ``measured_runs``
   timed calls;
4. records process-RSS deltas and output metadata;
5. unloads only models it loaded itself.

Models are executed strictly sequentially in the order given. One model's
failure is recorded on its ``BenchmarkModelResult`` and — with the default
``continue_on_error=True`` — does not affect the others.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

from obrian.benchmark.config import BenchmarkConfig
from obrian.benchmark.exceptions import BenchmarkCancelled, BenchmarkError
from obrian.benchmark.measurements import (
    environment_info,
    memory_delta,
    process_memory_bytes,
    summarize,
    time_call,
)
from obrian.benchmark.results import (
    BenchmarkModelResult,
    BenchmarkResult,
    inspect_output,
    new_experiment_id,
    recording_fingerprint,
    utc_now_iso,
)
from obrian.core.exceptions import OpenBrainError
from obrian.core.runtime import BrainRuntime
from obrian.data.recording import BrainRecording
from obrian.models.compatibility import inspect_compatibility

logger = logging.getLogger(__name__)


class Benchmark:
    """Compare several models on one recording under identical settings.

    ``recording`` accepts a ``BrainRecording`` or a path loadable via
    ``BrainRecording.from_file``. ``models`` is a list of registry ids
    (duplicates are kept — each entry is a separate measured run).

    Datasets/batch benchmarking are intentionally out of scope here:
    ``ModelHandle.encode_batch`` already provides bounded-memory batch
    inference; this class measures *per-model* latency/memory, which is only
    meaningful for a single fixed input.
    """

    def __init__(
        self,
        runtime: BrainRuntime,
        recording: BrainRecording | str | Path,
        models: list[str],
        config: BenchmarkConfig | None = None,
        **options: Any,
    ) -> None:
        if not models:
            raise BenchmarkError("Benchmark requires at least one model id.")
        self.runtime = runtime
        self.recording = self._as_recording(recording)
        self.model_ids = list(models)
        self.config = config or BenchmarkConfig(**options)
        self._cancel = threading.Event()

    # -- configuration ---------------------------------------------------------

    @staticmethod
    def _as_recording(recording: Any) -> BrainRecording:
        if isinstance(recording, BrainRecording):
            return recording
        if isinstance(recording, (str, Path)):
            try:
                return BrainRecording.from_file(recording)
            except Exception as e:
                raise BenchmarkError(f"Could not load recording '{recording}': {e}") from e
        raise BenchmarkError(
            f"Unsupported benchmark input {type(recording).__name__}; "
            "expected a path or BrainRecording."
        )

    def validate(self) -> list[str]:
        """Pre-flight checks; returns a list of problems (empty = ready).

        Checks that every model id exists in the registry — install/load
        failures are still possible and are captured per-model at run time.
        """
        problems: list[str] = []
        for model_id in self.model_ids:
            try:
                self.runtime.get_model(model_id)
            except OpenBrainError as e:
                problems.append(f"{model_id}: {e}")
        return problems

    def cancel(self) -> None:
        """Request cancellation; the run stops between models/runs."""
        self._cancel.set()

    # -- execution ---------------------------------------------------------------

    def run(self) -> BenchmarkResult:
        """Execute the benchmark; always returns a ``BenchmarkResult``.

        Individual model failures are captured in ``result.models`` — the
        method itself only raises for configuration-level problems (e.g. an
        empty model list, rejected at construction).
        """
        started = utc_now_iso()
        t0 = time.perf_counter()
        model_results: list[BenchmarkModelResult] = []
        status = "completed"
        for model_id in self.model_ids:
            if self._cancel.is_set():
                status = "cancelled"
                for remaining in self.model_ids[len(model_results) :]:
                    model_results.append(BenchmarkModelResult(model=remaining, status="cancelled"))
                break
            mr = self.run_model(model_id)
            model_results.append(mr)
            if mr.status == "error" and not self.config.continue_on_error:
                status = "partial"
                for remaining in self.model_ids[len(model_results) :]:
                    model_results.append(
                        BenchmarkModelResult(
                            model=remaining,
                            status="skipped",
                            skip_reason="aborted: continue_on_error=False",
                        )
                    )
                break
        if status == "completed":
            if any(m.status == "error" for m in model_results):
                status = "partial"
            if any(m.status == "skipped" for m in model_results) and not any(
                m.status == "ok" for m in model_results
            ):
                status = "partial"
        result = BenchmarkResult(
            experiment_id=new_experiment_id(),
            started_at=started,
            finished_at=utc_now_iso(),
            config=self.config.to_dict(),
            recording=self._recording_brief(),
            recording_fingerprint=recording_fingerprint(self.recording),
            models=model_results,
            environment=environment_info(),
            status=status,
            warnings=[f"{m.model}: {w}" for m in model_results for w in m.warnings],
        )
        logger.info(
            "benchmark %s finished: %d ok, %d error, %d skipped (%.2fs)",
            result.experiment_id,
            len(result.succeeded),
            len(result.failed),
            len(result.skipped),
            time.perf_counter() - t0,
        )
        return result

    def run_model(self, model_id: str) -> BenchmarkModelResult:
        """Benchmark a single model; failures become ``status="error"``."""
        mr = BenchmarkModelResult(model=model_id, status="pending")
        try:
            manifest = self.runtime.get_model(model_id)
            mr.model_name = manifest.name
            mr.version = manifest.version
            mr.inference_params = dict(self.config.inference_params)
        except OpenBrainError as e:
            mr.status = "error"
            mr.error_type = type(e).__name__
            mr.error = str(e)
            return mr

        # -- compatibility gate (before loading anything) ----------------------
        report = inspect_compatibility(manifest, self.recording)
        mr.compatibility_status = report.status
        mr.compatibility_findings = [f.to_dict() for f in report.findings]
        if report.status == "incompatible":
            mr.status = "skipped"
            mr.skip_reason = "incompatible recording/model"
            return mr
        if report.status == "requires_preprocessing":
            mr.status = "skipped"
            mr.skip_reason = "recording requires preprocessing: " + "; ".join(
                f.message for f in report.findings if f.level == "warning"
            )
            return mr
        if report.status == "unknown":
            if self.config.strict_compatibility:
                mr.status = "skipped"
                mr.skip_reason = "compatibility unknown (strict_compatibility=True)"
                return mr
            mr.warnings.append(
                "compatibility could not be fully verified; manifest lacks an "
                "input contract — result is not a compatibility guarantee"
            )

        # -- load + measure ------------------------------------------------------
        was_loaded = model_id in self.runtime.loaded_ids()
        loaded = False
        mem_method = "not measured"
        rss_before = None
        try:
            if self.config.measure_memory:
                rss_before, mem_method = process_memory_bytes()
            mr.device_requested = self.config.device
            handle, load_s = time_call(
                lambda: self.runtime.load(model_id, device=self.config.device),
                device=self.config.device,
            )
            loaded = True
            mr.load_seconds = load_s if self.config.measure_load_time else None
            mr.device_resolved = handle.device.resolved

            # warm-up (untimed for latency, timed for reporting)
            warm_t0 = time.perf_counter()
            for _ in range(self.config.warmup_runs):
                self._check_cancel(mr)
                handle.encode(self.recording, **self.config.inference_params)
            mr.warmup_runs_completed = self.config.warmup_runs
            mr.warmup_seconds = round(time.perf_counter() - warm_t0, 4)

            # measured runs
            samples: list[float] = []
            last_result = None
            for _ in range(self.config.measured_runs):
                self._check_cancel(mr)
                if self.config.measure_latency:
                    last_result, dt = time_call(
                        lambda: handle.encode(self.recording, **self.config.inference_params),
                        device=mr.device_resolved or "cpu",
                    )
                    samples.append(dt)
                else:
                    last_result = handle.encode(self.recording, **self.config.inference_params)
            mr.latency = summarize(samples)

            if last_result is not None:
                mr.provenance = dict(last_result.provenance or {})
                mr.output_info = inspect_output(last_result.output)
                if self.config.retain_outputs:
                    mr.output = _jsonable_output(last_result.output)
            if self.config.measure_memory:
                rss_after, _ = process_memory_bytes()
                mr.memory = memory_delta(rss_before, rss_after, mem_method)
            mr.status = "ok"
        except BenchmarkCancelled:
            mr.status = "cancelled"
            mr.skip_reason = "cancelled by user"
        except OpenBrainError as e:
            mr.status = "error"
            mr.error_type = type(e).__name__
            mr.error = str(e)
        except Exception as e:  # adapter failures are data, not crashes
            mr.status = "error"
            mr.error_type = type(e).__name__
            mr.error = str(e)
        finally:
            if loaded and not was_loaded:
                try:
                    self.runtime.unload(model_id)
                except Exception as e:  # unload failure shouldn't mask results
                    mr.warnings.append(f"unload failed: {e}")
        return mr

    # -- internals ------------------------------------------------------------------

    def _check_cancel(self, mr: BenchmarkModelResult) -> None:
        if self._cancel.is_set():
            raise BenchmarkCancelled()

    def _recording_brief(self) -> dict[str, Any]:
        rec = self.recording
        return {
            "modality": rec.modality,
            "sampling_rate": rec.sampling_rate,
            "n_channels": rec.n_channels,
            "n_samples": rec.n_samples,
            "duration_s": rec.duration,
            "units": rec.units,
            "source_path": str(rec.source_path) if rec.source_path else None,
            "source_format": rec.source_format,
        }


def _jsonable_output(output: Any) -> dict[str, Any]:
    """Keep array payloads as-is for npz extraction; pass through scalars."""
    if isinstance(output, dict):
        return dict(output)
    return {"value": output}
