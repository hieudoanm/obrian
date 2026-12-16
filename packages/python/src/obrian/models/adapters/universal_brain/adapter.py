"""Universal Brain adapter.

Wraps the official `universal_brain` package (github.com/facebookresearch/
universal-brain). That package is an optional dependency — it is imported
lazily so the rest of the runtime works without it.

Upstream API (verified on the model card):
    processor = load_processor("hf://facebook/universal-brain-base", device="eeg")
    encoder   = load_encoder("hf://facebook/universal-brain-base", device="eeg")
    inputs    = processor(path, starts=[...], duration=8)
    tokens    = encoder(**inputs)   # (windows, channels x patches, 768)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from obrian.core.exceptions import (
    ModelDependencyError,
    NotLoadedError,
    ValidationError,
)
from obrian.core.preprocessing import (
    PreprocessingRecord,
    Windowing,
)
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.base import BaseModelAdapter

# Upstream device names == our modality names for the five supported devices.
_DEVICE_MODALITY = {"eeg": "eeg", "meg": "meg", "ieeg": "ieeg", "fnirs": "fnirs", "fmri": "fmri"}


class UniversalBrainAdapter(BaseModelAdapter):
    """Adapter for facebook/universal-brain-* encoder checkpoints."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._processors: dict[str, Any] = {}
        self._encoders: dict[str, Any] = {}
        self._ub = None
        self._ref = None
        self._device = "cpu"

    # -- upstream imports -------------------------------------------------

    @staticmethod
    def _upstream():
        try:
            import universal_brain  # type: ignore[import-not-found]
        except ImportError as e:
            raise ModelDependencyError(
                "The 'universal-brain' model requires the upstream package and the "
                "Meta 'neuroai' packages (Python >= 3.12).\n"
                f"    {install_hint('universal-brain')}"
            ) from e
        _fix_neuraltrain_async_indices()
        return universal_brain

    # -- lifecycle --------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        ub = self._upstream()
        self._device = device
        # Prefer the local snapshot when `obrian pull` downloaded it; upstream
        # accepts hf:// ids and (unverified) local paths — see docs.
        artifact = self._checkpoint_dir()
        if artifact is not None:
            self._ref = str(artifact)
        else:
            repo = next((a.repository for a in self.manifest.artifacts if a.repository), None)
            if repo is None:
                raise ValidationError(f"Model '{self.manifest.id}' has no checkpoint artifact.")
            self._ref = f"hf://{repo}"
        self._ub = ub

    def unload(self) -> None:
        self._processors.clear()
        self._encoders.clear()
        self._ub = None
        self._ref = None

    def _get(self, modality: str):
        if modality not in self._processors:
            if self._ub is None:
                raise NotLoadedError("Adapter is not loaded. Call load() first.")
            if modality not in _DEVICE_MODALITY.values():
                raise ValidationError(f"Unsupported modality for Universal Brain: {modality}")
            self._processors[modality] = self._ub.load_processor(self._ref, device=modality)
            # Upstream's `device` arg selects the modality tokenizer, not
            # hardware. Hardware placement is the encoder's parameter device:
            # its _OnDevice wrapper runs each sub-batch on params[0].device.
            encoder = self._ub.load_encoder(self._ref, device=modality)
            self._encoders[modality] = encoder.to(self._device)
        return self._processors[modality], self._encoders[modality]

    # -- validation --------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality not in _DEVICE_MODALITY.values():
            raise ValidationError(
                f"Universal Brain does not support modality '{modality}'. "
                f"Supported: {sorted(_DEVICE_MODALITY.values())}"
            )
        # The upstream processor accepts file paths readable by MNE (or CIFTI
        # for fMRI). In-memory arrays are not yet supported by it.
        path = data.source_path or (data.data if isinstance(data.data, (str, Path)) else None)
        if path is None or not Path(path).exists():
            raise ValidationError(
                "Universal Brain requires a recording file path readable by MNE "
                "(e.g. .fif, .edf, BIDS). In-memory arrays are not yet supported."
            )
        if data.sampling_rate is not None:
            expected = {"eeg": 200, "meg": 200, "ieeg": 500, "fnirs": 5, "fmri": 1}[modality]
            # Informational only: upstream resamples as part of preprocessing.
            data.metadata.setdefault("expected_sampling_rate_hz", expected)

    # -- inference ---------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        modality = kwargs.pop("modality", None) or data.modality
        processor, encoder = self._get(modality)
        path = data.source_path or data.data
        starts = kwargs.pop("starts", None)
        # Pretraining window differs per device: 8 s for electrophysiology,
        # 16 s for fMRI/fNIRS (model card).
        duration = kwargs.pop("duration", 16 if modality in ("fmri", "fnirs") else 8)
        inputs = processor(path, starts=starts, duration=duration)
        import torch  # required by upstream; lazy so CLI metadata works without it

        with torch.no_grad():
            tokens = encoder(**inputs)
        params = list(encoder.parameters())
        return {
            "tokens": tokens,
            "shape": list(tokens.shape),
            "dtype": str(tokens.dtype),
            # Actual compute device = encoder parameter device (upstream
            # _OnDevice moves sub-batches there; tokens return on input device).
            "device": str(params[0].device) if params else "unknown",
            "preprocessing": PreprocessingRecord(
                windowing=Windowing(duration_s=duration),
                notes=[
                    "resampling, filtering, scaling and windowing are "
                    "delegated to the upstream universal-brain processor",
                ],
            ).to_dict(),
        }

    # -- info ---------------------------------------------------------------

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "embedding_dim": 768,
            "upstream": "facebookresearch/universal-brain",
        }

    # -- helpers -------------------------------------------------------------

    def _checkpoint_dir(self) -> Path | None:
        if self._model_dir is None:
            return None
        ckpt = self._model_dir / "checkpoints" / "checkpoint"
        return ckpt if ckpt.is_dir() else None


def _fix_neuraltrain_async_indices() -> None:
    """Work around a neuraltrain/MPS race in patch-index host->device copies.

    ``Patchifier._validated_patch_indices`` moves CPU index tensors with
    ``non_blocking=True``; on MPS that copy is not ordered against the reads
    that follow, so ``indices.min()/max()`` (and downstream gathers) can see
    uninitialized memory — observed as spurious "out-of-bounds indices"
    errors. Re-implement the method with a synchronous copy. Verified against
    neuraltrain 0.5.0; the body mirrors upstream except ``non_blocking``.
    """
    try:
        import torch
        from neuraltrain.pretrain import patching as _patching
        from neuraltrain.pretrain.named import BATCH
    except ImportError:
        return
    if getattr(_patching.Patchifier._validated_patch_indices, "_obrian_sync_copy", False):
        return

    @torch.compiler.disable  # type: ignore[misc]
    def _validated_patch_indices(self, data, positions, training):
        dim_size = int(data.tensor.shape[-1])
        indices = self.patch_indices(dim_size, positions, training).to(
            device=data.tensor.device, dtype=torch.long
        )
        if indices.ndim not in (2, 3):
            raise ValueError(
                f"{type(self).__name__}.patch_indices must return a 2D or 3D "
                f"tensor, got shape {tuple(indices.shape)}"
            )
        if indices.ndim == 3 and indices.shape[0] != data.size(BATCH):
            raise ValueError("batched patch indices must match the data batch size")
        if indices.numel() and indices.is_cuda:
            # on the GPU: .item() would sync every step
            torch._assert_async(
                ((indices >= 0) & (indices < dim_size)).all(),
                f"{type(self).__name__}.patch_indices returned out-of-bounds indices "
                f"for dimension length {dim_size}",
            )
        elif indices.numel():
            min_index = int(indices.min().item())
            max_index = int(indices.max().item())
            if min_index < 0 or max_index >= dim_size:
                raise ValueError(
                    f"{type(self).__name__}.patch_indices returned out-of-bounds "
                    f"indices for dimension length {dim_size}: "
                    f"[{min_index}, {max_index}]"
                )
        return indices

    _validated_patch_indices._obrian_sync_copy = True  # type: ignore[attr-defined]
    _patching.Patchifier._validated_patch_indices = _validated_patch_indices
