"""DesktopSDK — the GUI's single integration point with the OBrian SDK.

Every SDK call the application needs goes through here. UI code never imports
``obrian`` directly and never touches adapter internals. Heavy objects
(``BrainRuntime``, ``BrainRecording``) are created lazily — constructing the
catalogue must not load torch/MNE or any weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from obrian_desktop.core.workers import TaskManager


class DesktopSDK:
    """Thin, UI-friendly facade over ``obrian``.

    Threading contract: methods may be called from worker threads (the
    ``TaskManager`` guarantees serial-ish execution with max 2 workers).
    ``BrainRuntime`` itself is shared — the SDK serialises lifecycle ops with
    its own lock, and the GUI issues one inference at a time.
    """

    def __init__(self, tasks: TaskManager) -> None:
        self.tasks = tasks
        self._runtime = None  # lazy — BrainRuntime() is cheap but keep startup fast

    # -- runtime ---------------------------------------------------------------

    @property
    def runtime(self):
        if self._runtime is None:
            from obrian import BrainRuntime

            self._runtime = BrainRuntime()
        return self._runtime

    def status(self) -> dict[str, Any]:
        """Runtime snapshot: loaded models + resolved device."""
        return self.runtime.status()

    def device_info(self) -> Any:
        return self.runtime.device_info()

    # -- models ----------------------------------------------------------------

    def list_models(self, query: str = "", **filters: Any) -> list[Any]:
        """ModelManifest list. ``filters``: modality, task, status, installed."""
        installed = filters.pop("installed", None)
        return self.runtime.search_models(query, installed=installed, **filters)

    def get_model(self, model_id: str) -> Any:
        return self.runtime.get_model(model_id)

    def is_installed(self, model_id: str) -> bool:
        return self.runtime.is_installed(model_id)

    def installed_ids(self) -> set[str]:
        return {m.manifest.id for m in self.runtime.installed_models()}

    def pull(self, model_id: str) -> None:
        """Download + install a checkpoint. Blocking — call from a worker."""
        self.runtime.pull(model_id)

    def remove(self, model_id: str) -> None:
        self.runtime.remove(model_id)

    def loaded_ids(self) -> list[str]:
        return self.runtime.loaded_ids()

    def load(self, model_id: str, device: str = "auto") -> Any:
        """Load a model; returns ModelHandle. Blocking — call from a worker."""
        return self.runtime.load(model_id, device=device)

    def unload(self, model_id: str) -> None:
        self.runtime.unload(model_id)

    # -- compatibility -----------------------------------------------------------

    def inspect_compatibility(self, manifest: Any, recording: Any) -> Any:
        """CompatibilityReport for a manifest + BrainRecording."""
        from obrian.models.compatibility import inspect_compatibility

        return inspect_compatibility(manifest, recording)

    # -- recordings ---------------------------------------------------------------

    @staticmethod
    def load_recording(path: str | Path, modality: str | None = None) -> Any:
        """BrainRecording.from_file — blocking for large MNE files; worker only."""
        from obrian import BrainRecording

        return BrainRecording.from_file(path, modality=modality)

    @staticmethod
    def preview_channels(
        recording: Any, max_channels: int = 24, max_seconds: float = 10.0
    ) -> tuple[list[str], float, Any]:
        """Downsampled (names, effective_sfreq, data[ch, t]) for the signal viewer."""
        from obrian_desktop.core.preview import preview_channels

        return preview_channels(recording, max_channels=max_channels, max_seconds=max_seconds)

    # -- recording inspection (metadata-only, windowed reads, events) -----------

    @staticmethod
    def inspect_file(path: str | Path) -> dict[str, Any]:
        """Metadata-only probe — never loads signal data. See core.inspect."""
        from obrian_desktop.core.inspect import inspect_file

        return inspect_file(path)

    @staticmethod
    def read_window(path: str | Path, **kwargs: Any) -> dict[str, Any]:
        """Bounded, decimated channel×time slice for the signal viewer."""
        from obrian_desktop.core.inspect import read_window

        return read_window(path, **kwargs)

    @staticmethod
    def file_events(path: str | Path) -> list[dict[str, Any]]:
        """Events/annotations stored inside the recording file."""
        from obrian_desktop.core.inspect import file_events

        return file_events(path)

    # -- benchmark ---------------------------------------------------------------

    def make_benchmark(self, recording: Any, model_ids: list[str], **config: Any) -> Any:
        """``obrian.benchmark.Benchmark`` instance — worker thread only.

        The caller owns the returned object: call ``.run()`` for a full
        ``BenchmarkResult`` (serialise with ``.to_dict(include_outputs=False)``)
        or ``.run_model(id)`` per model, and ``.cancel()`` for cooperative
        cancellation between models/runs.
        """
        from obrian.benchmark.runner import Benchmark

        return Benchmark(self.runtime, recording, list(model_ids), **config)

    # -- result bundles (Visualization Studio) -------------------------------------

    @staticmethod
    def load_bundle(path: str | Path) -> tuple[str, Any]:
        """``.obrian`` bundle → ``("benchmark", BenchmarkResult)`` or
        ``("result", BrainResult)``. See ``core.bundles``."""
        from obrian_desktop.core.bundles import load_bundle

        return load_bundle(path)

    @staticmethod
    def result_arrays(result: Any) -> dict[str, Any]:
        """Array outputs of a ``BrainResult`` as ``{name: ndarray}``."""
        from obrian_desktop.core.bundles import result_arrays

        return result_arrays(result)

    @staticmethod
    def benchmark_figures(result: Any) -> list[dict[str, str]]:
        """Latency/memory/output-dimension PNGs for a ``BenchmarkResult``."""
        from obrian_desktop.core.bundles import benchmark_figures

        return benchmark_figures(result)

    # -- inference ------------------------------------------------------------------

    # -- probing + leaderboard sweeps ------------------------------------------

    @staticmethod
    def read_probe_csv(path: str | Path) -> list[dict[str, Any]]:
        from obrian.benchmark.userprobe import read_probe_csv

        return read_probe_csv(path)

    @staticmethod
    def run_probe(
        handle: Any,
        rows: list[dict[str, Any]],
        modality: str | None = None,
        base_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Frozen-embedding probe on user-labelled rows. Worker thread only."""
        from pathlib import Path as _P

        from obrian.benchmark.userprobe import run_probe

        base = _P(base_dir) if base_dir else None
        return run_probe(handle, rows, modality=modality, base_dir=base)

    @staticmethod
    def sweep_models(
        runtime: Any,
        rows: list[dict[str, Any]],
        models: list[str],
        task_id: str,
        modality: str | None = None,
        base_dir: str | Path | None = None,
        on_progress: Any = None,
    ) -> Any:
        """Cross-model probe sweep → Leaderboard aggregate. Worker thread only."""
        from pathlib import Path as _P

        from obrian.benchmark.sweep import sweep_models

        return sweep_models(
            runtime,
            rows,
            models,
            task_id=task_id,
            modality=modality,
            base_dir=_P(base_dir) if base_dir else None,
            on_progress=on_progress,
        )

    @staticmethod
    def leaderboard_save(board: Any, path: str | Path) -> Path:
        from pathlib import Path as _P

        board.save(_P(path))
        return _P(path)

    @staticmethod
    def leaderboard_rankings(board_dict: dict[str, Any]) -> dict[str, Any]:
        """Rankings + errored entries from a persisted ``obrian-leaderboard/1`` dict."""
        from obrian.benchmark.leaderboard import merge_boards

        merged = merge_boards([board_dict])  # recompute ranks over the stored tasks
        return merged["rankings"]

    # -- live streaming ----------------------------------------------------------

    @staticmethod
    def lsl_available() -> bool:
        try:
            import pylsl  # noqa: F401

            return True
        except ImportError:
            return False

    @staticmethod
    def scan_lsl_streams(timeout: float = 2.0) -> list[dict[str, Any]]:
        from obrian_desktop.core.live import scan_lsl_streams

        return scan_lsl_streams(timeout=timeout)

    @staticmethod
    def open_lsl_reader(name: str, window_s: float, step_s: float) -> Any:
        """Resolve one stream by name and cut fixed windows from its inlet.

        Raises ValidationError with the install hint when pylsl is missing,
        or a loud resolution failure — the lib layer owns those contracts.
        """
        from obrian.data.stream import open_lsl_reader

        return open_lsl_reader(
            name=name, type_=None, window_s=window_s, step_s=step_s, modality=None
        )

    @staticmethod
    def encode(handle: Any, recording: Any, **kwargs: Any) -> Any:
        """Run inference on an already-loaded ModelHandle. Worker thread only."""
        return handle.encode(recording, **kwargs)

    @staticmethod
    def result_summary(result: Any) -> dict[str, Any]:
        """JSON-safe description of a BrainResult for list/detail views."""
        prov = result.provenance or {}
        return {
            "model": result.model,
            "model_version": result.model_version,
            "task": result.task,
            "output_shape": result.output_shape,
            "output_dtype": result.output_dtype,
            "duration_seconds": result.duration_seconds,
            "device": prov.get("device", prov.get("runtime", {}).get("device")),
        }

    @staticmethod
    def load_result(path: str | Path) -> Any:
        from obrian import BrainResult

        return BrainResult.load(path)

    @staticmethod
    def save_result(result: Any, path: str | Path) -> Path:
        return result.save(path)


# Backwards-compatible alias — tests import this private helper directly.
from obrian_desktop.core.preview import read_path_preview as _read_path_preview  # noqa: E402, F401
