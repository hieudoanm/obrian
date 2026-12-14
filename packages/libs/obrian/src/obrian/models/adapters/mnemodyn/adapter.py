"""MnemoDyn adapter (vsingh-group/MnemoDyn 2025, MIT).

MnemoDyn (ORion backbone) is a wavelet-decomposition sequence model for
parcellated fMRI: each layer projects the input through a bottleneck,
decomposes it into wavelet levels with per-channel dense and region-sparse
convolutional mixing, and reconstructs the output sequence; four variants
(Orion 333/424/450/450-UKB, differing in parcellation atlas) are stacked
3-4 layers deep. Pretrained on HCP-style resting-state data; downstream
tasks freeze the backbone and read the last-timepoint output vector as the
embedding (upstream ``abide_classification.py``: ``U[:, -1, :]``).

The vendored inference subset lives under ``obrian/vendor/mnemodyn/``
(``orion.py`` + conv/dense helpers, MIT) — the Lightning wrapper is not
needed: checkpoints embed their architecture in ``hyper_parameters`` and
the ``model.``-prefixed state dict loads strictly into the bare
``StackedORionModel``.

Input contract (upstream ``HCPParcellatedDataset`` + downstream scripts):
  - parcellated BOLD series, exactly (n_rois, original_length) — 333 ROIs
    x 1200 timepoints for Orion-333 (Gordon333 + FreeSurfer subcortical),
    424 ROIs x 1200 for Orion-424, 450 ROIs x 1200 for Orion-450
    (Schaefer-400 cortical + Tian scale-III subcortical) and 450 ROIs x 490
    for Orion-450-UKB (UK Biobank scans are shorter); the length is read
    from the checkpoint's embedded ``original_length`` and mismatched
    lengths are rejected, as upstream does;
  - ``robust_scaler`` normalization fit on the data being encoded (the
    upstream downstream-task contract — no training statistics ship with
    the checkpoints): subtract each parcel's temporal mean, then subtract
    the per-parcel median and divide by the per-parcel IQR of the raw
    data, with zero-IQR replaced by 30000 exactly as upstream;
  - Hermite cubic spline coefficients (torchcde
    ``hermite_cubic_coefficients_with_backward_differences``) of the
    batch, time grid ``arange(0, 1, 1/original_length)``.

Output: last-timepoint output vector per recording (333/424/450-d).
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
    Windowing,
)
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.base import BaseModelAdapter

_N_TIMES_DEFAULT = 1200  # HCP variants; Orion-450-UKB uses 490 (checkpoint-declared)
_DURATION = 1.0  # upstream time grid spans [0, duration)


class MnemoDynAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"
        self._n_rois: int | None = None
        self._n_times: int | None = None

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            import torchcde  # noqa: F401 — spline coefficients at encode time

            from obrian.vendor.mnemodyn.orion import create_stacked_ORion_model
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, einops, torchcde, "
                f"pytorch-wavelets and PyWavelets. {install_hint('mnemodyn')}"
            ) from e
        from obrian.core.device import detect_device

        self._device = detect_device(device).resolved
        ckpt_path = self._checkpoint_path()
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        hp = ckpt.get("hyper_parameters")
        if not hp or "D_out" not in hp:
            raise ValidationError(
                f"MnemoDyn checkpoint at {ckpt_path} has no embedded hyper_parameters — "
                "cannot reconstruct the architecture."
            )
        layer_overrides = [{"D_out": v} for v in hp["D_out"]]
        model = create_stacked_ORion_model(
            num_layers=len(layer_overrides), layer_kwargs=layer_overrides, **hp
        )
        state = {k[len("model.") :]: v for k, v in ckpt["state_dict"].items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise ValidationError(
                f"MnemoDyn checkpoint mismatch: missing={missing[:4]} unexpected={unexpected[:4]}"
            )
        del ckpt
        self._n_rois = int(hp["D"])
        self._n_times = int(hp["original_length"])
        model.to(self._device).eval()
        self._model = model
        self._torch = torch

    def unload(self) -> None:
        self._model = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "fmri":
            raise ValidationError(f"'{self.manifest.id}' supports fmri only, got '{modality}'.")
        arr = self._as_array(data)
        if arr.ndim != 2:
            raise ValidationError(
                f"MnemoDyn expects a (n_rois, n_times) parcellated BOLD array, "
                f"got shape {arr.shape}."
            )
        n_times = self._expected_times()
        if n_times is not None and arr.shape[1] != n_times:
            raise ValidationError(
                f"'{self.manifest.id}' requires exactly {n_times} timepoints (upstream "
                f"rejects other lengths), got {arr.shape[1]}."
            )
        if self._n_rois is not None and arr.shape[0] != self._n_rois:
            raise ValidationError(
                f"'{self.manifest.id}' expects {self._n_rois} ROIs for its atlas, "
                f"got {arr.shape[0]}."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        import torchcde

        arr = self._as_array(data).astype(np.float32)  # (n_rois, n_times)
        n_rois = arr.shape[0]

        # robust_scaler, fit on the recording itself (upstream downstream-task
        # contract: stats are fit on the dataset being encoded, not shipped).
        n_times = arr.shape[1]
        x = arr.T[None]  # (1, n_times, n_rois) — upstream layout
        median = np.median(x.reshape(-1, n_rois), axis=0)
        q25, q75 = np.nanpercentile(x.reshape(-1, n_rois), [25, 75], axis=0)
        iqr = q75 - q25
        iqr = np.where(iqr == 0, 30000.0, iqr)
        x = x - x.mean(axis=1, keepdims=True)
        x = (x - median) / iqr
        x = torch.from_numpy(x.astype(np.float32)).to(self._device)

        preprocessing = PreprocessingRecord(
            scaling=Scaling(
                method="robust_scaler_self_fit",
                scope="per_channel",
                params={"zero_iqr_fill": 30000},
            ),
            normalization=(
                "per-parcel temporal mean subtraction, then (x - per-parcel median) / "
                "per-parcel IQR of the raw data, stats fit on the recording itself "
                "(upstream downstream-task contract)"
            ),
            channels=ChannelSelection(
                names=[f"ROI {i}" for i in range(n_rois)],
                count=n_rois,
                mode="all",
            ),
            windowing=Windowing(
                window_samples=n_times,
                input_samples=arr.shape[1],
                n_windows=1,
                discarded_samples=arr.shape[1] - n_times,
                incomplete="drop",
                duration_s=None,
            ),
            geometry="input must already be parcellated in the variant's atlas",
            notes=[
                "Hermite cubic spline coefficients (backward differences) via torchcde",
                "embedding = last-timepoint output vector U[:, -1, :] (upstream contract)",
            ],
        ).to_dict()

        with torch.no_grad():
            coeffs = torchcde.hermite_cubic_coefficients_with_backward_differences(x)
            time = (
                torch.arange(0, _DURATION, _DURATION / n_times, device=x.device)
                .float()
                .unsqueeze(0)
            )
            out = model(x, coeffs, time)
        emb = out[:, -1, :].float()
        return {
            "embeddings": emb,
            "output_series": out[:, :, :].float(),
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": str(next(model.parameters()).device),
            "preprocessing": preprocessing,
        }

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "n_rois": self._n_rois,
            "n_timepoints": self._n_times,
            "upstream": "vsingh-group/MnemoDyn",
        }

    # -- helpers ----------------------------------------------------------------

    def _expected_times(self) -> int | None:
        if self._n_times is not None:
            return self._n_times
        try:
            value = (self.manifest.input.window or {}).get("duration_timepoints")
            return int(value) if value is not None else None
        except AttributeError:
            return None

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob("model.ckpt"))
            if hits:
                return hits[0]
        raise NotLoadedError(
            f"MnemoDyn checkpoint not found under {self._model_dir}. "
            f"Run `obrian pull {self.manifest.id}` first."
        )

    @staticmethod
    def _as_array(data: BrainRecording) -> np.ndarray:
        d = data.data
        if data.source_path is not None or isinstance(d, (str, Path)):
            path = data.source_path or Path(d)
            if path.suffix == ".npz":
                z = np.load(path)
                key = list(z.keys())[0]
                return np.asarray(z[key], dtype=np.float32)
            if path.suffix == ".npy":
                return np.asarray(np.load(path), dtype=np.float32)
            raise ValidationError(
                f"MnemoDyn reads parcellated series from .npy/.npz or arrays, got '{path}'."
            )
        return np.asarray(d, dtype=np.float32)
