"""BrainComparator: run several models over one recording and compare *facts*.

Scientific restriction: outputs of different models are NOT assumed
comparable — different embedding dims, objectives and preprocessing. The
comparison records shapes, dtypes, timing, device, provenance completeness
and verification status. No similarity metrics are computed unless the user
asks for them explicitly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from obrian.core.exceptions import ComparatorError, OpenBrainError, ValidationError
from obrian.core.result import BrainResult
from obrian.core.runtime import BrainRuntime
from obrian.data.recording import BrainRecording


@dataclass
class ModelRun:
    """One model's outcome inside a comparison."""

    model: str
    status: str  # "ok" | "error"
    result: BrainResult | None = None
    error_type: str | None = None
    error: str | None = None
    duration_seconds: float | None = None
    device: str | None = None
    output_shape: list[int] | None = None
    output_dtype: str | None = None
    checkpoint_revisions: dict[str, str | None] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)
    compatibility: str | None = None  # CompatibilityReport.status


@dataclass
class ComparisonResult:
    """Structured output of ``BrainComparator.run``."""

    recording: dict[str, Any]
    runs: list[ModelRun]

    @property
    def results(self) -> list[ModelRun]:
        return self.runs

    @property
    def succeeded(self) -> list[ModelRun]:
        return [r for r in self.runs if r.status == "ok"]

    @property
    def failed(self) -> list[ModelRun]:
        return [r for r in self.runs if r.status != "ok"]

    def summary(self) -> dict[str, Any]:
        """Compact per-model facts table (no cross-model similarity claims)."""
        return {
            "recording": self.recording,
            "n_models": len(self.runs),
            "n_succeeded": len(self.succeeded),
            "n_failed": len(self.failed),
            "models": [
                {
                    "model": r.model,
                    "status": r.status,
                    "output_shape": r.output_shape,
                    "output_dtype": r.output_dtype,
                    "duration_seconds": r.duration_seconds,
                    "device": r.device,
                    "compatibility": r.compatibility,
                    "error": r.error,
                }
                for r in self.runs
            ],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "recording": self.recording,
            "runs": [
                {
                    "model": r.model,
                    "status": r.status,
                    "error_type": r.error_type,
                    "error": r.error,
                    "duration_seconds": r.duration_seconds,
                    "device": r.device,
                    "output_shape": r.output_shape,
                    "output_dtype": r.output_dtype,
                    "checkpoint_revisions": r.checkpoint_revisions,
                    "verification": r.verification,
                    "compatibility": r.compatibility,
                    "result": r.result.to_dict() if r.result is not None else None,
                }
                for r in self.runs
            ],
        }

    def save(self, directory: str | Path) -> Path:
        """Write ``comparison.json`` plus per-model ``<id>.npz``/provenance."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        # result dicts may contain tensors — project them to JSON-safe form
        for run in payload["runs"]:
            if run["result"] is not None:
                run["result"] = json.loads(_json_safe(run["result"]))
        (out / "comparison.json").write_text(json.dumps(payload, indent=2))
        from obrian.core.exceptions import ResultSerializationError

        for r in self.runs:
            if r.result is None:
                continue
            safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in r.model)
            try:
                r.result.save(out / f"{safe}.npz")
            except ResultSerializationError:
                pass  # non-array outputs simply have no npz
            try:
                r.result.save_metadata(out / f"{safe}.provenance.json")
            except ResultSerializationError:
                pass
        return out


def _json_safe(value: Any) -> str:
    def _default(v: Any) -> Any:
        if hasattr(v, "detach"):
            import numpy as np

            a = v.detach().cpu().numpy()
            return {"__array__": True, "shape": list(a.shape), "dtype": str(a.dtype)}
        try:
            import numpy as np

            if isinstance(v, np.ndarray):
                return {"__array__": True, "shape": list(v.shape), "dtype": str(v.dtype)}
        except ImportError:
            pass
        return str(v)

    return json.dumps(value, default=_default)


class BrainComparator:
    """Execute multiple models over one recording, sequentially and safely."""

    def __init__(self, runtime: BrainRuntime | None = None) -> None:
        self.runtime = runtime or BrainRuntime()

    def run(
        self,
        models: list[str],
        recording: str | Path | BrainRecording,
        *,
        device: str = "auto",
        **params: Any,
    ) -> ComparisonResult:
        """Encode ``recording`` with each model; failures are isolated per model."""
        rec = self._as_recording(recording)
        runs: list[ModelRun] = []
        for model_id in models:
            runs.append(self._run_one(model_id, rec, device, params))
        return ComparisonResult(recording=_recording_brief(rec), runs=runs)

    # -- internals ---------------------------------------------------------------

    def _as_recording(self, recording: Any) -> BrainRecording:
        if isinstance(recording, BrainRecording):
            return recording
        if isinstance(recording, (str, Path)):
            try:
                return BrainRecording.from_file(recording)
            except Exception as e:
                raise ComparatorError(f"Could not load recording '{recording}': {e}") from e
        raise ComparatorError(
            f"Unsupported comparator input {type(recording).__name__}; "
            "expected path or BrainRecording."
        )

    def _run_one(
        self, model_id: str, rec: BrainRecording, device: str, params: dict[str, Any]
    ) -> ModelRun:
        run = ModelRun(model=model_id, status="error")
        try:
            manifest = self.runtime.get_model(model_id)
            run.verification = {m: v.model_dump() for m, v in (manifest.verification or {}).items()}
            if rec.modality not in manifest.modalities:
                raise ValidationError(
                    f"Model '{model_id}' does not support modality '{rec.modality}'."
                )
            with self.runtime.load(model_id, device=device) as handle:
                run.compatibility = handle.compatibility(rec).status
                result = handle.encode(rec, **params)
            run.status = "ok"
            run.result = result
            run.duration_seconds = result.duration_seconds
            run.device = result.metadata.get("device")
            run.output_shape = result.output_shape
            run.output_dtype = result.output_dtype
            prov = result.provenance or {}
            run.checkpoint_revisions = prov.get("checkpoint_revisions") or {}
        except OpenBrainError as e:
            run.error_type = type(e).__name__
            run.error = str(e)
        except Exception as e:  # adapter-level failures are data, not crashes
            run.error_type = type(e).__name__
            run.error = str(e)
        return run


def _recording_brief(rec: BrainRecording) -> dict[str, Any]:
    return {
        "modality": rec.modality,
        "sampling_rate": rec.sampling_rate,
        "n_channels": rec.n_channels,
        "n_samples": rec.n_samples,
        "duration_s": rec.duration,
        "source_path": str(rec.source_path) if rec.source_path else None,
        "source_format": rec.source_format,
    }
