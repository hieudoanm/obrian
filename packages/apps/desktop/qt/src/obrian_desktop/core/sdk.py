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
        return {m.id for m in self.runtime.installed_models()}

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
        """Downsampled (names, effective_sfreq, data[ch, t]) for the signal viewer.

        ``data`` may be a numpy path (file-backed .npy via mmap), an ndarray,
        or an MNE path — MNE reads are cropped + decimated to bound memory.
        Returns float32 arrays; raises on unsupported payloads.
        """
        import numpy as np

        data = recording.data
        sfreq = float(recording.sampling_rate or 0.0)
        names = list(recording.channel_names or [])

        if isinstance(data, np.ndarray):
            arr = data
            if arr.ndim == 3:
                arr = arr[0]
            if arr.shape[-2] != arr.shape[0] and arr.ndim == 2:
                pass  # already (ch, t)
            n_ch = arr.shape[-2] if arr.ndim == 2 else arr.shape[0]
            if arr.ndim == 2 and arr.shape[0] != n_ch:
                arr = arr.T
        elif isinstance(data, Path):
            arr, names, sfreq = _read_path_preview(data, names, sfreq, max_seconds)
        else:
            raise TypeError(f"Cannot preview recording payload of type {type(data).__name__}")

        if arr.ndim != 2:
            raise ValueError(f"Preview expects 2-D channel x time data, got {arr.shape}")
        n_ch = min(arr.shape[0], max_channels)
        arr = arr[:n_ch]
        names = names[:n_ch] if names else [f"ch{i}" for i in range(n_ch)]

        n_times = arr.shape[1]
        target = int(max_seconds * sfreq) if sfreq else n_times
        if n_times > target:
            step = max(1, n_times // max(1, int(target)))
            arr = arr[:, ::step]
            sfreq = sfreq / step if sfreq else 0.0
        # Bound total points for rendering
        max_pts = 4000
        if arr.shape[1] > max_pts:
            step = int(np.ceil(arr.shape[1] / max_pts))
            arr = arr[:, ::step]
            sfreq = sfreq / step if sfreq else 0.0
        return names, float(sfreq or 0.0), np.asarray(arr, dtype=np.float32)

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

    # -- inference ------------------------------------------------------------------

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


def _read_path_preview(path: Path, names: list[str], sfreq: float, max_seconds: float):
    """Read a bounded preview from a file-backed recording."""
    import numpy as np

    suffix = path.suffix.lower()
    if suffix in (".npy", ".npz"):
        if suffix == ".npz":
            z = np.load(path)
            arr = z[z.files[0]]
        else:
            arr = np.load(path, mmap_mode="r")
        if arr.ndim == 3:
            arr = arr[0]
        return np.asarray(arr, dtype=np.float32), names, sfreq

    # MNE-readable formats — crop to max_seconds before reading data.
    try:
        import mne
    except ImportError as e:
        raise RuntimeError(
            "Previewing this file format requires MNE-Python (install obrian[models])."
        ) from e
    raw = mne.io.read_raw(path, preload=False, verbose="ERROR")
    picks = mne.pick_types(raw.info, meg=True, eeg=True, fnirs=True, seeg=True, ecog=True)
    duration = min(max_seconds, raw.times[-1] if raw.n_times else max_seconds)
    raw.crop(0, duration)
    arr = raw.get_data(picks=picks).astype(np.float32)
    ch_names = [raw.ch_names[i] for i in picks]
    return arr, ch_names or names, float(raw.info["sfreq"])
