"""BrainPipeline: high-level run() over files, recordings and datasets.

Thin orchestration over BrainRuntime/ModelHandle — no preprocessing is added
and model lifecycle is delegated to the runtime's context-manager ownership.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from obrian.core.exceptions import PipelineError
from obrian.core.result import BatchResult, BrainResult
from obrian.core.runtime import BrainRuntime
from obrian.data.dataset import BrainDataset
from obrian.data.recording import BrainRecording


@dataclass
class PipelineConfig:
    """Reusable run configuration."""

    model: str | None = None
    device: str = "auto"
    output_dir: str | Path | None = None
    modality: str | None = None
    params: dict[str, Any] = field(default_factory=dict)


class BrainPipeline:
    """``pipeline.run(input)`` for one recording, file, or whole dataset."""

    def __init__(
        self,
        runtime: BrainRuntime | None = None,
        *,
        model: str | None = None,
        device: str = "auto",
        output_dir: str | Path | None = None,
        modality: str | None = None,
        **params: Any,
    ) -> None:
        self.runtime = runtime or BrainRuntime()
        self.config = PipelineConfig(
            model=model,
            device=device,
            output_dir=Path(output_dir) if output_dir else None,
            modality=modality,
            params=dict(params),
        )

    # -- public -----------------------------------------------------------------

    def run(
        self,
        input: str | Path | BrainRecording | BrainDataset,
        *,
        model: str | None = None,
        modality: str | None = None,
        device: str | None = None,
        output_dir: str | Path | None = None,
        retain_results: bool = True,
        **params: Any,
    ) -> BrainResult | BatchResult:
        """Run inference.

        - ``str``/``Path`` → loaded via ``BrainRecording.from_file``
        - ``BrainRecording`` → encoded directly
        - ``BrainDataset`` → ``encode_batch`` over all entries (continue-on-
          error); ``retain_results=False`` keeps only stubs and ``output_dir``
          streams each result to disk as it completes
        """
        model_id = model or self.config.model
        if model_id is None:
            raise PipelineError("No model specified (pass model= or configure the pipeline).")
        device = device or self.config.device
        modality = modality or self.config.modality
        out_dir = Path(output_dir) if output_dir else self.config.output_dir
        merged_params = {**self.config.params, **params}

        if isinstance(input, BrainDataset):
            return self._run_dataset(
                input, model_id, device, modality, out_dir, retain_results, merged_params
            )
        recording = self._as_recording(input, modality)
        with self.runtime.load(model_id, device=device) as handle:
            result = handle.encode(recording, **merged_params)
        self._save_single(result, out_dir)
        return result

    # -- internals ---------------------------------------------------------------

    def _as_recording(self, input: Any, modality: str | None) -> BrainRecording:
        if isinstance(input, BrainRecording):
            return input
        if isinstance(input, (str, Path)):
            try:
                return BrainRecording.from_file(input, modality=modality)
            except Exception as e:
                raise PipelineError(f"Could not load recording '{input}': {e}") from e
        raise PipelineError(
            f"Unsupported pipeline input {type(input).__name__}; "
            "expected path, BrainRecording or BrainDataset."
        )

    def _run_dataset(
        self,
        dataset: BrainDataset,
        model_id: str,
        device: str,
        modality: str | None,
        out_dir: Path | None,
        retain_results: bool,
        params: dict[str, Any],
    ) -> BatchResult:
        if len(dataset) == 0:
            raise PipelineError("Cannot run pipeline on an empty dataset.")
        # Cheap upfront check from scan-time metadata; entries whose modality
        # could not be probed are still validated per-recording by encode().
        if modality is not None:
            for e in dataset.entries:
                if e.modality is not None and e.modality != modality:
                    raise PipelineError(
                        f"Recording '{e.recording_id}' has modality '{e.modality}', "
                        f"expected '{modality}'."
                    )
        # Lazy: each recording is loaded only when encode_batch reaches it.
        # output_dir/retain_results are enforced inside encode_batch so results
        # stream to disk instead of accumulating in memory.
        recordings = (dataset[i] for i in range(len(dataset)))
        with self.runtime.load(model_id, device=device) as handle:
            return handle.encode_batch(
                recordings,
                continue_on_error=True,
                retain_results=retain_results,
                output_dir=out_dir,
                **params,
            )

    def _save_single(self, result: BrainResult, out_dir: Path | None) -> None:
        if out_dir is None:
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        result.save(out_dir / f"{result.model}.npz")
        result.save_metadata(out_dir / f"{result.model}.provenance.json")
