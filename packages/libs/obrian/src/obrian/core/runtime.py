"""The inference engine: load models lazily, run encode, unload explicitly."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable, Sized
from pathlib import Path
from typing import Any

from obrian.core.config import Config
from obrian.core.device import DeviceInfo, detect_device
from obrian.core.exceptions import (
    ModelExecutionError,
    ModelLoadError,
    NotLoadedError,
    UnsupportedCapabilityError,
    ValidationError,
)
from obrian.core.model_manager import ModelManager
from obrian.core.provenance import collect_provenance
from obrian.core.result import BatchFailure, BatchResult, BatchStub, BrainResult
from obrian.data.formats import validate_recording
from obrian.data.recording import BrainRecording
from obrian.models.capabilities import ModelCapabilities
from obrian.models.compatibility import CompatibilityReport, inspect_compatibility
from obrian.models.loader import load_adapter
from obrian.models.manifest import ModelManifest

ProgressCallback = Callable[[int, int | None, BrainResult | BatchStub | None], None]

logger = logging.getLogger(__name__)


class ModelHandle:
    """A loaded model: thin wrapper over its adapter with provenance.

    Context-manager semantics: ``with runtime.load("id") as model`` unloads
    the model on exit — but only when no other context still holds it. Plain
    ``runtime.load()`` without ``with`` keeps the model loaded until
    ``runtime.unload()``/``runtime.close()`` as before.
    """

    def __init__(
        self,
        adapter: Any,
        manifest: ModelManifest,
        device: DeviceInfo,
        checkpoint_hashes: dict[str, str] | None = None,
        checkpoint_revisions: dict[str, str | None] | None = None,
        runtime: BrainRuntime | None = None,
    ) -> None:
        self.adapter = adapter
        self.manifest = manifest
        self.device = device
        self.checkpoint_hashes = checkpoint_hashes or {}
        self.checkpoint_revisions = checkpoint_revisions or {}
        self._runtime = runtime
        self._active = True
        # Serialises adapter.encode vs adapter.unload: unload waits for any
        # in-flight inference to finish before releasing weights.
        self._encode_lock = threading.Lock()

    @property
    def id(self) -> str:
        return self.manifest.id

    @property
    def is_loaded(self) -> bool:
        return self._active

    # -- introspection ------------------------------------------------------------

    def info(self) -> dict[str, Any]:
        """Manifest facts + live device state."""
        return {
            "id": self.manifest.id,
            "name": self.manifest.name,
            "version": self.manifest.version,
            "modalities": list(self.manifest.modalities),
            "capabilities": list(self.manifest.capabilities),
            "device": self.device.resolved,
            "requested_device": self.device.requested,
            "backend": self.device.backend,
            "is_loaded": self.is_loaded,
        }

    def capabilities(self) -> list[str]:
        return list(self.manifest.capabilities)

    def supported_modalities(self) -> list[str]:
        return list(self.manifest.modalities)

    def device_info(self) -> DeviceInfo:
        return self.device

    @property
    def name(self) -> str:
        return self.manifest.name

    @property
    def version(self) -> str:
        return self.manifest.version

    @property
    def capabilities_detail(self) -> ModelCapabilities:
        """Structured capabilities with per-modality verification levels."""
        return ModelCapabilities.from_manifest(self.manifest)

    def compatibility(self, recording: BrainRecording) -> CompatibilityReport:
        """Inspect whether ``recording`` can be fed to this model.

        Conservative: reports ``compatible`` / ``requires_preprocessing`` /
        ``incompatible`` / ``unknown`` plus structured findings. Never
        transforms data.
        """
        return inspect_compatibility(self.manifest, recording)

    # -- context manager -------------------------------------------------------

    def __enter__(self) -> ModelHandle:
        if self._runtime is not None:
            self._runtime._acquire(self)
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self._runtime is not None:
            self._runtime._release(self)

    # -- inference --------------------------------------------------------------

    def encode(self, recording: BrainRecording, **kwargs: Any) -> BrainResult:
        with self._encode_lock:
            if not self._active:
                raise NotLoadedError(f"Model '{self.id}' is not loaded.")
            return self._encode_locked(recording, **kwargs)

    def _encode_locked(self, recording: BrainRecording, **kwargs: Any) -> BrainResult:
        if "encode" not in self.manifest.capabilities:
            raise UnsupportedCapabilityError(
                f"Model '{self.id}' does not support 'encode'. "
                f"Capabilities: {self.manifest.capabilities}"
            )
        modality = kwargs.pop("modality", None) or recording.modality
        if modality not in self.manifest.modalities:
            raise ValidationError(
                f"Modality '{modality}' is not supported by '{self.id}'. "
                f"Supported: {self.manifest.modalities}"
            )
        validate_recording(recording)
        self.adapter.validate_input(recording, modality=modality)
        start = time.perf_counter()
        try:
            output = self.adapter.encode(recording, modality=modality, **kwargs)
        except Exception as e:
            raise ModelExecutionError(
                f"Model '{self.id}' failed on {recording.modality} recording "
                f"{recording.source_path or '<in-memory>'}: {e}"
            ) from e
        duration = time.perf_counter() - start
        return BrainResult(
            model=self.manifest.id,
            model_version=self.manifest.version,
            task="encode",
            output=output,
            metadata={
                "modality": modality,
                "device": self.device.resolved,
                "duration_seconds": round(duration, 4),
            },
            provenance=collect_provenance(
                model_id=self.manifest.id,
                model_version=self.manifest.version,
                checkpoint_hash=(
                    next(iter(self.checkpoint_hashes.values()), None)
                    if len(self.checkpoint_hashes) == 1
                    else self.checkpoint_hashes or None
                ),
                checkpoint_revisions=self.checkpoint_revisions or None,
                device=output.get("device") or self.device.resolved
                if isinstance(output, dict)
                else self.device.resolved,
                requested_device=self.device.requested,
                backend=self.device.backend,
                input_format=recording.source_format or "unknown",
                modality=modality,
                sampling_rate=recording.sampling_rate,
                output_shape=(output.get("shape") if isinstance(output, dict) else None),
                output_dtype=(output.get("dtype") if isinstance(output, dict) else None),
                preprocessing=(
                    output.get("preprocessing")
                    if isinstance(output, dict)
                    else recording.metadata.get("preprocessing")
                ),
                inference_params=kwargs or None,
                recording_id=(recording.metadata.get("dataset") or {}).get("id"),
                source_path=(str(recording.source_path) if recording.source_path else None),
                operations=recording.metadata.get("operations") or None,
            ),
        )

    def encode_batch(
        self,
        recordings: Iterable[BrainRecording],
        *,
        continue_on_error: bool = False,
        on_progress: ProgressCallback | None = None,
        retain_results: bool = True,
        output_dir: str | Path | None = None,
        cancel_event: threading.Event | None = None,
        **kwargs: Any,
    ) -> BatchResult:
        """Run ``encode`` over recordings sequentially.

        Results stay aligned with input order; failures are recorded per
        index. ``kwargs`` are forwarded to every ``encode`` call (e.g. model
        params — a ``modality`` override applies to all items).

        Iterables are consumed lazily — a generator or dataset is never
        materialised into a list. ``on_progress`` receives ``total=None``
        when the input has no ``len()``.

        Memory control: ``retain_results=False`` keeps only a ``BatchStub``
        (identity + shape/duration, no arrays) per recording. ``output_dir``
        persists each successful result immediately as ``<id>.npz`` +
        ``<id>.provenance.json`` — combine both for bounded-memory batch runs.
        ``cancel_event`` (a ``threading.Event``) stops the batch cleanly
        between recordings; ``BatchResult.cancelled`` reports it.
        """
        total = len(recordings) if isinstance(recordings, Sized) else None
        out_dir = Path(output_dir) if output_dir else None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
        results: list[BrainResult | BatchStub | None] = []
        failures: list[BatchFailure] = []
        start = time.perf_counter()
        cancelled = False
        for i, rec in enumerate(recordings):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            result: BrainResult | None = None
            try:
                result = self.encode(rec, **kwargs)
            except Exception as e:  # per-recording isolation is the point
                if not continue_on_error:
                    raise
                failures.append(
                    BatchFailure(
                        index=i,
                        error_type=type(e).__name__,
                        message=str(e),
                        recording=str(rec.source_path) if rec.source_path else None,
                    )
                )
            entry: BrainResult | BatchStub | None = result
            if result is not None:
                saved = self._persist_batch_result(result, rec, i, out_dir)
                if not retain_results:
                    entry = BatchStub(
                        index=i,
                        recording=_recording_label(rec, i),
                        duration_seconds=result.duration_seconds,
                        output_shape=result.output_shape,
                        saved_paths=saved,
                    )
            results.append(entry)
            if on_progress is not None:
                on_progress(i + 1, total, entry)
        return BatchResult(
            results=results,
            failures=failures,
            duration_seconds=round(time.perf_counter() - start, 4),
            cancelled=cancelled,
        )

    @staticmethod
    def _persist_batch_result(
        result: BrainResult,
        rec: BrainRecording,
        index: int,
        out_dir: Path | None,
    ) -> dict[str, str]:
        """Write ``<id>.npz`` + ``<id>.provenance.json`` when ``out_dir`` set."""
        if out_dir is None:
            return {}
        label = _recording_label(rec, index)
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in label)
        saved: dict[str, str] = {}
        try:
            saved["npz"] = str(result.save(out_dir / f"{safe}.npz"))
        except Exception:
            pass  # non-array outputs have no npz — provenance still written
        try:
            saved["provenance"] = str(result.save_metadata(out_dir / f"{safe}.provenance.json"))
        except Exception:
            pass
        return saved

    def unload(self) -> None:
        """Unload the model. Idempotent.

        When the handle belongs to a ``BrainRuntime`` the runtime registry is
        updated too — ``runtime.loaded_ids()`` never reports a model that is
        no longer loaded. Safe to call directly, via ``runtime.unload()``, or
        on context-manager exit.
        """
        if not self._active:
            return
        if self._runtime is not None:
            self._runtime._drop(self)
        else:
            self._unload_adapter()

    def _unload_adapter(self) -> None:
        """Unload the adapter, waiting for any in-flight ``encode`` first."""
        with self._encode_lock:
            try:
                self.adapter.unload()
            finally:
                self._active = False


class BrainRuntime:
    """Entry point for the Python SDK."""

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or Config()
        self.manager = ModelManager(self.config)
        self._loaded: dict[str, ModelHandle] = {}
        self._ctx_counts: dict[str, int] = {}
        # Guards _loaded/_ctx_counts. ModelHandle._encode_lock separately
        # serialises inference vs unload, so a thread can encode while another
        # loads a different model.
        self._lock = threading.RLock()

    # -- queries --------------------------------------------------------

    def list_models(self) -> list[ModelManifest]:
        return self.manager.registry.list()

    def get_model(self, model_id: str) -> ModelManifest:
        return self.manager.get_manifest(model_id)

    def search_models(
        self,
        query: str = "",
        *,
        modality: str | None = None,
        task: str | None = None,
        status: str | None = None,
        installed: bool | None = None,
    ) -> list[ModelManifest]:
        """Search the registry. ``query`` is a case-insensitive substring over
        id, name and modalities; the keyword filters narrow further."""
        q = query.lower()
        out = []
        for m in self.list_models():
            if q and not (
                q in m.id.lower() or q in m.name.lower() or any(q in mod for mod in m.modalities)
            ):
                continue
            if modality is not None and modality not in m.modalities:
                continue
            if task is not None and task not in m.capabilities:
                continue
            if status is not None and m.status != status:
                continue
            if installed is not None and self.manager.is_installed(m.id) != installed:
                continue
            out.append(m)
        return out

    # -- installation (delegates to ModelManager; same code path as the CLI) ----

    def pull(self, model_id: str):
        """Download + verify + atomically install a model checkpoint."""
        logger.info("pulling model %s", model_id)
        return self.manager.pull(model_id)

    def remove(self, model_id: str) -> None:
        """Delete an installed model's files (registry entry kept)."""
        logger.info("removing model %s", model_id)
        self.manager.remove(model_id)

    def is_installed(self, model_id: str) -> bool:
        return self.manager.is_installed(model_id)

    def installed_models(self):
        """InstalledModel records (manifest + path + size) for pulled models."""
        return self.manager.list_installed()

    def status(self) -> dict[str, Any]:
        """Runtime snapshot: loaded models and resolved default device."""
        return {
            "loaded": self.loaded_ids(),
            "n_loaded": len(self._loaded),
            "device": detect_device().resolved,
        }

    def get_loaded_models(self) -> list[ModelHandle]:
        """Handles for every currently loaded model (sorted by id)."""
        with self._lock:
            return [self._loaded[k] for k in sorted(self._loaded)]

    def device_info(self) -> DeviceInfo:
        return detect_device()

    # -- lifecycle ------------------------------------------------------

    def load(self, model_id: str, device: str = "auto") -> ModelHandle:
        with self._lock:
            return self._load_locked(model_id, device)

    def _load_locked(self, model_id: str, device: str) -> ModelHandle:
        if model_id in self._loaded:
            handle = self._loaded[model_id]
            resolved = detect_device(device).resolved
            if resolved != handle.device.resolved:
                raise ValidationError(
                    f"Model '{model_id}' is already loaded on "
                    f"'{handle.device.resolved}', not '{resolved}'. "
                    "Unload it first or reuse the loaded handle."
                )
            return handle
        manifest = self.manager.get_manifest(model_id, installed_only=True)
        info = detect_device(device)
        if info.resolved not in manifest.supported_devices:
            raise ValidationError(
                f"Device '{info.resolved}' not supported by '{model_id}'. "
                f"Supported: {manifest.supported_devices}"
            )
        adapter = load_adapter(manifest, model_dir=self.manager.model_dir(model_id))
        try:
            adapter.load(device=info.resolved)
        except Exception as e:
            raise ModelLoadError(
                f"Failed to load model '{model_id}' on '{info.resolved}': {e}"
            ) from e
        handle = ModelHandle(
            adapter,
            manifest,
            info,
            checkpoint_hashes=self.manager.checkpoint_hashes(model_id),
            checkpoint_revisions=self.manager.artifact_revisions(model_id),
            runtime=self,
        )
        self._loaded[model_id] = handle
        self.manager.mark_loaded(model_id, info.resolved)
        logger.debug("loaded %s on %s", model_id, info.resolved)
        return handle

    def unload(self, model_id: str) -> None:
        with self._lock:
            handle = self._loaded.get(model_id)
            if handle is None:
                raise NotLoadedError(f"Model '{model_id}' is not loaded.")
            self._drop(handle)

    def _drop(self, handle: ModelHandle) -> None:
        """Remove ``handle`` from the registry and unload its adapter once.

        Called with ``self._lock`` held (directly or via ``unload``/``_release``);
        ``handle._unload_adapter`` then waits for in-flight inference.
        """
        self._loaded.pop(handle.id, None)
        self._ctx_counts.pop(handle.id, None)
        try:
            handle._unload_adapter()
        finally:
            self.manager.mark_unloaded(handle.id)
            logger.debug("unloaded %s", handle.id)

    def get_loaded(self, model_id: str) -> ModelHandle:
        with self._lock:
            try:
                return self._loaded[model_id]
            except KeyError:
                raise NotLoadedError(f"Model '{model_id}' is not loaded.") from None

    def loaded_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._loaded)

    def close(self) -> None:
        """Unload every loaded model and release runtime resources."""
        with self._lock:
            for model_id in list(self._loaded):
                try:
                    self._drop(self._loaded[model_id])
                except Exception:
                    pass  # shutdown must not mask the original error path
            self._ctx_counts.clear()

    shutdown = close

    # -- context-manager ownership -------------------------------------------

    def _acquire(self, handle: ModelHandle) -> None:
        with self._lock:
            self._ctx_counts[handle.id] = self._ctx_counts.get(handle.id, 0) + 1

    def _release(self, handle: ModelHandle) -> None:
        with self._lock:
            count = self._ctx_counts.get(handle.id, 0) - 1
            if count > 0:
                self._ctx_counts[handle.id] = count
                return
            self._ctx_counts.pop(handle.id, None)
            drop = handle.id in self._loaded
        if drop:
            self.unload(handle.id)

    def __enter__(self) -> BrainRuntime:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def _recording_label(rec: BrainRecording, index: int) -> str:
    """Stable per-recording name for batch outputs: dataset id > file stem > index."""
    ds = rec.metadata.get("dataset") or {}
    if ds.get("id"):
        return str(ds["id"])
    if rec.source_path:
        return rec.source_path.stem
    return f"recording-{index:05d}"
