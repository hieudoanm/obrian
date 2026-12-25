"""CortexMAE adapter (MedARC; ICML 2026 — "Scaling Vision Transformers for fMRI").

Code: github.com/MedARC-AI/CortexMAE (Apache-2.0); weights: HF
``medarc/CortexMAE`` (CC-BY-NC-4.0 — see upstream LICENSE.models).

Input contract (from the authors' ``cortex_mae`` package, not invented):
  - Schaefer-400 parcellated, per-parcel z-scored BOLD timeseries as a
    ``(400, n_timepoints)`` float array (.npy or sidecar .npz);
  - the upstream ``SchaeferReader`` normally produces this by parcel-averaging
    CIFTI surface timeseries; OBrian has no CIFTI ingestion yet, so callers
    must supply the parcellated series themselves;
  - internally the series is transposed to upstream ``(T, 400)`` layout,
    z-scored per parcel via ``cortex_mae.nisc.scale`` and fed to
    ``CortexMAE.run_embedding`` as a pre-built sample dict — identical to the
    authors' ``read_sample`` output, bypassing only the file reader.

Output: CLS + register + patch embeddings per temporal window
(``EmbeddingOutput`` from ``run_embedding``).

Limitations: only the ``cortex_mae_parcel`` (Schaefer-400) checkpoint is
exposed; the flat-map/volume variants need CIFTI/NIfTI inputs OBrian cannot
read yet. Temporal windowing/cropping follows the checkpoint's own config.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from obrian.core.exceptions import (
    ModelDependencyError,
    NotLoadedError,
    ValidationError,
)
from obrian.core.preprocessing import (
    ChannelSelection,
    PreprocessingRecord,
    Scaling,
)
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.base import BaseModelAdapter

_N_ROIS = 400  # Schaefer-400
_CKPT_NAME = "cortex_mae_parcel"  # input_space_v3/schaefer400 variant
_MIN_TIMEPOINTS = 16  # conservative floor; exact window comes from ckpt args


class CortexMAEAdapter(BaseModelAdapter):
    # Parcellation + checkpoint label are class attributes so atlas variants
    # (Schaefer-1000, A424) can subclass with their own constants.
    _n_rois = _N_ROIS
    _ckpt_name = _CKPT_NAME
    _min_timepoints = _MIN_TIMEPOINTS
    _atlas = "Schaefer-400"

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._nisc = None

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            from cortex_mae import nisc
            from cortex_mae.inference import CortexMAE
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'cortexmae' model requires the cortex_mae package. "
                f"{install_hint('cortexmae')}"
            ) from e
        local = self._local_checkpoint()
        if local is not None:
            self._model = CortexMAE.from_checkpoint(str(local), device=device)
        else:
            self._model = CortexMAE.from_pretrained(self._ckpt_name, device=device)
        self._nisc = nisc

    def unload(self) -> None:
        self._model = None
        self._nisc = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "fmri":
            raise ValidationError(f"'cortexmae' supports fmri only, got '{modality}'.")
        arr = self._as_array(data)
        if arr.ndim != 2 or arr.shape[0] != self._n_rois:
            raise ValidationError(
                f"CortexMAE expects a ({self._n_rois}, n_timepoints) array of "
                f"{self._atlas}-parcellated BOLD timeseries, got shape {arr.shape}."
            )
        if arr.shape[1] < self._min_timepoints:
            raise ValidationError(f"Need >= {self._min_timepoints} timepoints, got {arr.shape[1]}.")

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        arr = self._as_array(data).astype(np.float32)
        series = arr.T  # upstream layout: (T, 400)

        # replicate cortex_mae.inference.read_sample: per-parcel z-score,
        # float16 series + per-parcel mean/std for the optional coord un-normalize
        scaled, mean, std = self._nisc.scale(series.astype(np.float64))
        # upstream Transform resamples to TR=1.0s when |tr - 1| > 0.1 — pass the
        # recording's real TR (sampling_rate is Hz) so resampling stays correct
        fs = getattr(data, "sampling_rate", None)
        tr = 1.0 / fs if fs else 1.0
        sample = {
            "bold": scaled.astype(np.float16),
            "mean": mean.astype(np.float32),
            "std": std.astype(np.float32),
            "tr": float(tr),
        }

        preprocessing = PreprocessingRecord(
            scaling=Scaling(method="zscore", scope="per_channel", params={}),
            normalization="per-parcel z-score (cortex_mae.nisc.scale)",
            channels=ChannelSelection(
                names=[f"{self._atlas} parcel {i}" for i in range(self._n_rois)],
                count=self._n_rois,
                mode="all",
            ),
            geometry=f"{self._atlas} parcels (cortex_mae ParcelUnmask)",
            padding="none — parcel dim is the model's spatial axis",
            notes=[
                f"input must already be {self._atlas}-parcellated BOLD timeseries",
                "temporal windowing/cropping follows the checkpoint config",
            ],
        ).to_dict()

        out = model.run_embedding(sample, batch_size=kwargs.get("batch_size", 8))
        cls = out.cls_embeds
        patches = out.patch_embeds
        result: dict[str, Any] = {
            "shape": list(cls.shape) if cls is not None else list(patches.shape),
            "dtype": str(cls.dtype) if cls is not None else str(patches.dtype),
            "device": str(model.get_device()),
            "preprocessing": preprocessing,
        }
        if cls is not None:
            result["embeddings"] = cls
            result["cls_tokens"] = cls
        if patches is not None:
            result["patch_embeddings"] = patches
            result["mean_patch_embeddings"] = patches.mean(dim=1)
        if out.reg_embeds is not None:
            result["register_embeddings"] = out.reg_embeds
        return result

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "checkpoint": self._ckpt_name,
            "n_rois": self._n_rois,
            "upstream": "medarc/CortexMAE",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _local_checkpoint(self) -> Path | None:
        if self._model_dir is None:
            return None
        hits = sorted(self._model_dir.rglob("checkpoint-last.pth"))
        return hits[0] if hits else None

    @staticmethod
    def _as_array(data: BrainRecording) -> np.ndarray:
        d = data.data
        if data.source_path is not None or isinstance(d, (str, Path)):
            path = data.source_path or Path(d)
            if path.suffix == ".npz":
                z = np.load(path)
                d = z[z.files[0]]
            else:
                d = np.load(path)
        arr = np.asarray(d, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        return arr
