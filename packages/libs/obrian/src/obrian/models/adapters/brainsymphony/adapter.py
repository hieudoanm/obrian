"""BrainSymphony adapter (Khajehnejad et al., MIT — multimodal fMRI encoder).

Upstream: github.com/Moein-Khajehnejad/BrainSymphony — modular encoders for
functional signals and structural graphs. The v0 checkpoint trains the
functional branch (temporal + spatial + context transformers with a
ROI-wise Perceiver readout) on 450-ROI parcellated fMRI of exactly 200
timepoints. The package is vendored unmodified (MIT) under
``obrian/vendor/brainsymphony/``; only the functional branch is exposed here
(the structural branch consumes dMRI adjacency matrices, which are not an
OBrian input modality).

Input contract (upstream README, not invented):
  - parcellated fMRI time series ``(450, n_timepoints)`` as a float array;
  - non-overlapping windows of exactly 200 timepoints (the checkpoint's
    fixed temporal extent);
  - per-ROI z-score normalization over the window — upstream performs no
    preprocessing itself and documents that "numerical scaling must stay
    consistent across training and inference" without publishing the exact
    scaler; z-scored BOLD is the standard for this literature and is what
    the pretraining batch shapes (zero-mean unit-variance ROI series)
    imply. This is a documented best-effort contract, not a verified
    upstream match.

Caveat: positional encodings are *learnable per ROI index*, so ROI ordering
must match pretraining; upstream does not name the parcellation beyond the
ROI count. Treat embeddings as comparable only within a fixed parcellation.

Output: mean-pooled ROI-token embedding, 128-d per window.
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

_N_ROIS = 450
_WINDOW = 200  # timepoints — fixed by the checkpoint


class BrainSymphonyAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'brainsymphony' model requires torch. {install_hint('brainsymphony')}"
            ) from e
        try:
            from obrian.vendor.brainsymphony.checkpoint import load_checkpoint
        except ImportError as e:
            raise ModelDependencyError(
                f"The vendored BrainSymphony package failed to import ({e}). "
                f"{install_hint('brainsymphony')}"
            ) from e
        weight = self._resolve_weight()
        self._model = load_checkpoint(str(weight), device=device)
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "fmri":
            raise ValidationError(f"'brainsymphony' supports fmri only, got '{modality}'.")
        arr = self._as_array(data)
        if arr.ndim != 2:
            raise ValidationError(
                f"BrainSymphony expects a (450, n_time) parcellated time series, "
                f"got shape {arr.shape}."
            )
        if arr.shape[0] != _N_ROIS:
            raise ValidationError(
                f"BrainSymphony expects {_N_ROIS} ROIs on axis 0, got {arr.shape[0]}."
            )
        if arr.shape[1] < _WINDOW:
            raise ValidationError(
                f"BrainSymphony needs at least {_WINDOW} timepoints, got {arr.shape[1]}."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        arr = self._as_array(data).astype(np.float32)

        n_win = arr.shape[1] // _WINDOW
        windows = arr[:, : n_win * _WINDOW].reshape(_N_ROIS, n_win, _WINDOW)
        windows = np.transpose(windows, (1, 0, 2))  # (n_win, rois, time)
        # per-ROI z-score within each window (see module docstring)
        mu = windows.mean(axis=-1, keepdims=True)
        sd = windows.std(axis=-1, keepdims=True)
        windows = (windows - mu) / np.maximum(sd, 1e-8)

        x = torch.from_numpy(windows.astype(np.float32)).to(self._device)
        with torch.no_grad():
            out = model(fmri=x, reconstruct=False)
        emb = out["embedding"]
        return {
            "embeddings": emb,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": str(emb.device),
            "preprocessing": PreprocessingRecord(
                scaling=Scaling(
                    method="zscore",
                    scope="per_channel",
                    params={"per_window": True, "unit": "roi"},
                ),
                normalization="per-ROI z-score within each 200-TP window",
                channels=ChannelSelection(
                    names=[f"ROI {i}" for i in range(_N_ROIS)],
                    count=_N_ROIS,
                    mode="all",
                ),
                windowing=Windowing(
                    window_samples=_WINDOW,
                    input_samples=int(arr.shape[1]),
                    n_windows=n_win,
                    discarded_samples=int(arr.shape[1] - n_win * _WINDOW),
                    incomplete="drop",
                    overlap_samples=0,
                ),
                geometry="450-ROI parcellated time series",
                notes=[
                    "upstream publishes no exact scaler; z-scored BOLD assumed "
                    "(documented divergence risk)",
                    "learnable per-index positional encodings: ROI ordering must match pretraining",
                    "functional branch only; structural (dMRI adjacency) branch not exposed",
                ],
            ).to_dict(),
        }

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "checkpoint": "checkpoints/v0/brainsymphony.pt",
            "n_rois": _N_ROIS,
            "upstream": "Moein-Khajehnejad/BrainSymphony",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _resolve_weight(self) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob("brainsymphony.pt"))
            if hits:
                return hits[0]
        raise ValidationError(
            f"BrainSymphony weight file 'brainsymphony.pt' not found under "
            f"{self._model_dir}. Run `obrian pull {self.manifest.id}` first."
        )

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
