"""Benchmark result structures and ``.obrian`` persistence.

``BenchmarkResult.save`` writes a self-contained ``.obrian`` zip — the same
convention as ``BrainResult.save``: ``benchmark.json`` holds everything
except array payloads, which live in ``arrays.npz`` and are referenced by
``{"__array_ref__": key}`` markers. No pickle; ``np.load`` uses
``allow_pickle=False``.
"""

from __future__ import annotations

import hashlib
import io
import json
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from obrian.benchmark.exceptions import BenchmarkError
from obrian.benchmark.measurements import LatencyStats, MemorySample

if TYPE_CHECKING:
    import numpy as np

    from obrian.data.recording import BrainRecording

_FORMAT = "obrian-benchmark"
_FORMAT_VERSION = 1


def recording_fingerprint(recording: BrainRecording) -> str:
    """Stable content fingerprint for reproducibility tracking.

    Hashes the recording's descriptive metadata plus the array bytes when the
    data is materialised and reasonably sized (<512 MiB). File-backed or huge
    recordings fall back to shape/dtype metadata only — the fingerprint then
    identifies *which* recording slot, not its exact contents.
    """
    import numpy as np

    info = recording.info()
    info.pop("metadata", None)
    meta = json.dumps(info, sort_keys=True, default=str)
    h = hashlib.sha256(meta.encode())
    data = recording.data
    if isinstance(data, np.ndarray) and data.nbytes <= 512 * 1024 * 1024:
        h.update(data.tobytes())
    else:
        h.update(
            json.dumps(
                {"shape": list(recording.shape or ()), "dtype": recording.dtype},
                sort_keys=True,
                default=str,
            ).encode()
        )
    return h.hexdigest()[:16]


def _is_array_like(value: Any) -> bool:
    if value is None or isinstance(value, (str, bytes, bool, int, float)):
        return False
    if hasattr(value, "detach"):
        return True
    try:
        import numpy as np
    except ImportError:
        return False
    return isinstance(value, np.ndarray)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    import numpy as np

    return np.asarray(value)


def _extract_arrays(value: Any, prefix: str, arrays: dict[str, np.ndarray]) -> Any:
    """Replace array payloads with ``{"__array_ref__": key}`` markers."""
    if _is_array_like(value):
        key = prefix.replace(".", "_").replace("[", "_").replace("]", "")
        arrays[key] = _to_numpy(value)
        return {"__array_ref__": key}
    if isinstance(value, dict):
        return {k: _extract_arrays(v, f"{prefix}.{k}", arrays) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_extract_arrays(v, f"{prefix}.{i}", arrays) for i, v in enumerate(value)]
    return value


def _resolve_arrays(value: Any, arrays: dict[str, np.ndarray], path: Path) -> Any:
    if isinstance(value, dict):
        if set(value) == {"__array_ref__"}:
            key = value["__array_ref__"]
            if key not in arrays:
                raise BenchmarkError(f"Benchmark '{path}' references missing array '{key}'.")
            return arrays[key]
        return {k: _resolve_arrays(v, arrays, path) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_arrays(v, arrays, path) for v in value]
    return value


def inspect_output(output: Any) -> dict[str, Any]:
    """Best-effort structural description of one model output.

    The category is assigned only from keys the adapter actually produced —
    ``embeddings`` → embedding, ``predictions``/``probs``/``logits`` →
    prediction, ``reconstruction`` → reconstruction, anything else → ``other``.
    This is a shape/key inspection, not a semantic claim about the output.
    """
    if not isinstance(output, dict):
        return {"category": "other", "shape": None, "dtype": None, "has_nan": None}
    category = "other"
    for key, cat in (
        ("embeddings", "embedding"),
        ("cls_tokens", "embedding"),
        ("mean_patch_embeddings", "embedding"),
        ("predictions", "prediction"),
        ("probs", "prediction"),
        ("probabilities", "prediction"),
        ("logits", "prediction"),
        ("labels", "prediction"),
        ("reconstruction", "reconstruction"),
    ):
        if key in output and output[key] is not None:
            category = cat
            break
    arrays = {k: v for k, v in output.items() if _is_array_like(v)}
    shape = dtype = None
    has_nan: bool | None = None
    if arrays:
        first = _to_numpy(next(iter(arrays.values())))
        shape, dtype = list(first.shape), str(first.dtype)
        if first.dtype.kind == "f":
            import numpy as np

            has_nan = bool(not np.isfinite(first).all())
    return {
        "category": category,
        "shape": shape or output.get("shape"),
        "dtype": dtype or (str(output["dtype"]) if output.get("dtype") else None),
        "has_nan_or_inf": has_nan,
        "n_array_fields": len(arrays),
    }


@dataclass
class BenchmarkModelResult:
    """Everything measured/observed for one model in a benchmark run."""

    model: str
    status: str = "pending"  # ok | error | skipped | cancelled
    model_name: str | None = None
    version: str | None = None
    compatibility_status: str | None = None
    compatibility_findings: list[dict[str, Any]] = field(default_factory=list)
    skip_reason: str | None = None
    error_type: str | None = None
    error: str | None = None
    device_requested: str | None = None
    device_resolved: str | None = None
    load_seconds: float | None = None
    warmup_runs_completed: int = 0
    warmup_seconds: float | None = None
    latency: LatencyStats = field(default_factory=LatencyStats)
    memory: MemorySample = field(default_factory=lambda: MemorySample(None, "not measured"))
    output: dict[str, Any] = field(default_factory=dict)
    output_info: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    inference_params: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self, *, include_output: bool = True) -> dict[str, Any]:
        d = {
            "model": self.model,
            "status": self.status,
            "model_name": self.model_name,
            "version": self.version,
            "compatibility_status": self.compatibility_status,
            "compatibility_findings": self.compatibility_findings,
            "skip_reason": self.skip_reason,
            "error_type": self.error_type,
            "error": self.error,
            "device_requested": self.device_requested,
            "device_resolved": self.device_resolved,
            "load_seconds": self.load_seconds,
            "warmup_runs_completed": self.warmup_runs_completed,
            "warmup_seconds": self.warmup_seconds,
            "latency": self.latency.to_dict(),
            "memory": self.memory.to_dict(),
            "output_info": self.output_info,
            "provenance": self.provenance,
            "inference_params": self.inference_params,
            "warnings": self.warnings,
        }
        if include_output and self.output:
            d["output"] = self.output
        return d


@dataclass
class BenchmarkResult:
    """Top-level outcome of ``Benchmark.run()``."""

    experiment_id: str
    started_at: str
    finished_at: str
    config: dict[str, Any]
    recording: dict[str, Any]
    recording_fingerprint: str
    models: list[BenchmarkModelResult]
    environment: dict[str, Any]
    status: str = "completed"  # completed | partial | failed | cancelled
    warnings: list[str] = field(default_factory=list)

    # -- reporting ---------------------------------------------------------------

    @property
    def succeeded(self) -> list[BenchmarkModelResult]:
        return [m for m in self.models if m.status == "ok"]

    @property
    def failed(self) -> list[BenchmarkModelResult]:
        return [m for m in self.models if m.status == "error"]

    @property
    def skipped(self) -> list[BenchmarkModelResult]:
        return [m for m in self.models if m.status in ("skipped", "cancelled")]

    def summary(self) -> list[dict[str, Any]]:
        """One row per model — the comparison table (facts only, no ranking
        claims about scientific quality)."""
        rows = []
        for m in self.models:
            rows.append(
                {
                    "model": m.model,
                    "name": m.model_name,
                    "status": m.status,
                    "compatibility": m.compatibility_status,
                    "device": m.device_resolved,
                    "load_s": m.load_seconds,
                    "median_latency_s": m.latency.median,
                    "mean_latency_s": m.latency.mean,
                    "latency_std_s": m.latency.std,
                    "memory_bytes": m.memory.value_bytes,
                    "output_category": (m.output_info or {}).get("category"),
                    "output_shape": (m.output_info or {}).get("shape"),
                    "output_dtype": (m.output_info or {}).get("dtype"),
                    "error": m.error,
                }
            )
        return rows

    def summary_frame(self):
        """``summary()`` as a pandas DataFrame — requires the ``pandas`` extra."""
        try:
            import pandas as pd
        except ImportError as e:
            raise BenchmarkError(
                "summary_frame() requires pandas. Install with: pip install 'obrian[benchmark]'"
            ) from e
        return pd.DataFrame(self.summary())

    def to_dict(self, *, include_outputs: bool = True) -> dict[str, Any]:
        return {
            "format": _FORMAT,
            "format_version": _FORMAT_VERSION,
            "experiment_id": self.experiment_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "config": self.config,
            "recording": self.recording,
            "recording_fingerprint": self.recording_fingerprint,
            "environment": self.environment,
            "warnings": self.warnings,
            "models": [m.to_dict(include_output=include_outputs) for m in self.models],
        }

    # -- persistence ---------------------------------------------------------------

    def save(self, path: str | Path, *, include_outputs: bool = True) -> Path:
        """Write a ``.obrian`` benchmark bundle (JSON + arrays.npz)."""
        out_path = Path(path)
        if out_path.suffix != ".obrian":
            out_path = out_path.with_suffix(".obrian")
        arrays: dict[str, np.ndarray] = {}
        payload = {
            "format": _FORMAT,
            "format_version": _FORMAT_VERSION,
            "experiment_id": self.experiment_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "config": self.config,
            "recording": self.recording,
            "recording_fingerprint": self.recording_fingerprint,
            "environment": self.environment,
            "warnings": self.warnings,
            "models": [
                _extract_arrays(m.to_dict(include_output=include_outputs), f"model{i}", arrays)
                for i, m in enumerate(self.models)
            ],
        }
        try:
            meta_json = json.dumps(payload)
        except (TypeError, ValueError) as e:
            raise BenchmarkError(f"Benchmark result is not JSON-serialisable: {e}") from e
        arrays_bytes = None
        if arrays:
            buf = io.BytesIO()
            import numpy as np

            np.savez(buf, **arrays)
            arrays_bytes = buf.getvalue()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.name + ".tmp")
        try:
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("benchmark.json", meta_json)
                if arrays_bytes is not None:
                    zf.writestr("arrays.npz", arrays_bytes)
            tmp.replace(out_path)
        finally:
            tmp.unlink(missing_ok=True)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> BenchmarkResult:
        """Reload a ``.obrian`` benchmark bundle written by :meth:`save`."""
        p = Path(path)
        if p.suffix != ".obrian":
            raise BenchmarkError(
                f"BenchmarkResult.load expects a '.obrian' bundle, got '{p.suffix}'."
            )
        try:
            with zipfile.ZipFile(p) as zf:
                meta = json.loads(zf.read("benchmark.json"))
                arrays: dict[str, np.ndarray] = {}
                if "arrays.npz" in zf.namelist():
                    import numpy as np

                    with zf.open("arrays.npz") as fh:
                        npz = np.load(fh, allow_pickle=False)
                        arrays = {k: npz[k] for k in npz.files}
        except (zipfile.BadZipFile, KeyError, json.JSONDecodeError) as e:
            raise BenchmarkError(f"Invalid benchmark bundle '{p}': {e}") from e
        if meta.get("format") != _FORMAT:
            raise BenchmarkError(f"'{p}' is not an obrian-benchmark bundle.")

        models = []
        for m in meta.get("models", []):
            resolved = _resolve_arrays(m, arrays, p)
            models.append(
                BenchmarkModelResult(
                    model=resolved["model"],
                    status=resolved.get("status", "ok"),
                    model_name=resolved.get("model_name"),
                    version=resolved.get("version"),
                    compatibility_status=resolved.get("compatibility_status"),
                    compatibility_findings=resolved.get("compatibility_findings") or [],
                    skip_reason=resolved.get("skip_reason"),
                    error_type=resolved.get("error_type"),
                    error=resolved.get("error"),
                    device_requested=resolved.get("device_requested"),
                    device_resolved=resolved.get("device_resolved"),
                    load_seconds=resolved.get("load_seconds"),
                    warmup_runs_completed=resolved.get("warmup_runs_completed", 0),
                    warmup_seconds=resolved.get("warmup_seconds"),
                    latency=LatencyStats(
                        samples=tuple((resolved.get("latency") or {}).get("samples") or ()),
                        unit=(resolved.get("latency") or {}).get("unit", "s"),
                    ),
                    memory=MemorySample(
                        resolved.get("memory", {}).get("value_bytes"),
                        resolved.get("memory", {}).get("method", "restored"),
                        limitation=resolved.get("memory", {}).get("limitation"),
                    ),
                    output=resolved.get("output") or {},
                    output_info=resolved.get("output_info") or {},
                    provenance=resolved.get("provenance") or {},
                    inference_params=resolved.get("inference_params") or {},
                    warnings=resolved.get("warnings") or [],
                )
            )
        return cls(
            experiment_id=meta["experiment_id"],
            started_at=meta["started_at"],
            finished_at=meta["finished_at"],
            config=meta.get("config") or {},
            recording=meta.get("recording") or {},
            recording_fingerprint=meta.get("recording_fingerprint", ""),
            models=models,
            environment=meta.get("environment") or {},
            status=meta.get("status", "completed"),
            warnings=meta.get("warnings") or [],
        )

    # -- visualisations ------------------------------------------------------------

    def plot_latency(self, **kwargs: Any):
        from obrian.benchmark import visualization

        return visualization.plot_latency(self, **kwargs)

    def plot_memory(self, **kwargs: Any):
        from obrian.benchmark import visualization

        return visualization.plot_memory(self, **kwargs)

    def plot_output_dimensions(self, **kwargs: Any):
        from obrian.benchmark import visualization

        return visualization.plot_output_dimensions(self, **kwargs)

    def plot_embeddings(self, method: str = "pca", **kwargs: Any):
        from obrian.benchmark import visualization

        return visualization.plot_embeddings(self, method=method, **kwargs)

    def export_figures(
        self,
        directory: str | Path,
        *,
        formats: tuple[str, ...] = ("png", "svg"),
        dpi: int = 150,
    ) -> list[Path]:
        """Render the standard figures at 16:9 and save as PNG/SVG.

        Returns the written paths. ``dpi`` applies to raster formats only.
        """
        from obrian.benchmark import visualization

        return visualization.export_figures(self, directory, formats=formats, dpi=dpi)


def new_experiment_id() -> str:
    return uuid.uuid4().hex[:12]


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
