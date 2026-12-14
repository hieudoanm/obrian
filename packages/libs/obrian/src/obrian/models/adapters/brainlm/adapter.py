"""BrainLM adapter (van Dijk Lab, Yale; ViT-MAE on parcellated fMRI).

Paper: arXiv 2309.XXXXX / ICLR 2024; code vendored unmodified from
github.com/vandijklab/BrainLM (CC BY-NC-ND 4.0 — see vendor/NOTICE).

Input contract (from the authors' tutorial, not invented):
  - A424-parcellated, per-parcel normalized BOLD timeseries as a
    ``(424, n_timepoints)`` float array (.npy or sidecar .npz);
  - non-overlapping windows of 200 timepoints (TRs);
  - parcels reordered by the Y coordinate of A424_Coordinates.dat;
  - scaled by 1/5.6430855, repeated to 3 channels, padded with -1 to the
    model's 432x432 "image".

Output: CLS token per window (768-d for the 111M checkpoint).

Limitations: no CIFTI/NIfTI/BIDS ingestion yet — users must supply the
parcellated timeseries themselves (e.g. via their toolkit).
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

_N_PARCELS = 424
_WINDOW = 200  # timepoints per window (tutorial `length`)
_SCALE = 5.6430855  # tutorial `max_val_to_scale`
_SUBFOLDER = "vitmae_111M"


class BrainLMAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"
        self._reorder: np.ndarray | None = None

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from transformers import ViTMAEConfig

            from obrian.vendor.brainlm_mae.modeling_vit_mae_with_padding import (
                ViTMAEForPreTraining,
            )
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'brainlm' model requires transformers. {install_hint('brainlm')}"
            ) from e
        repo = self._checkpoint_ref()
        subfolder = self._subfolder()
        config = ViTMAEConfig.from_pretrained(repo, subfolder=subfolder)
        config.update(
            {
                "mask_ratio": 0.75,
                "timepoint_patching_size": 20,
                "num_timepoints_per_voxel": 200,
                "hidden_dropout_prob": 0.0,
                "attention_probs_dropout_prob": 0.0,
            }
        )
        config.train_mode = "auto_encode"  # required by random_masking (tutorial)
        self._model = ViTMAEForPreTraining.from_pretrained(repo, config=config, subfolder=subfolder)
        self._model.to(device).eval()
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._torch = None
        self._reorder = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "fmri":
            raise ValidationError(f"'brainlm' supports fmri only, got '{modality}'.")
        arr = self._as_array(data)
        if arr.ndim != 2 or arr.shape[0] != _N_PARCELS:
            raise ValidationError(
                f"BrainLM expects a ({_N_PARCELS}, n_timepoints) array of "
                f"A424-parcellated BOLD timeseries, got shape {arr.shape}."
            )
        if arr.shape[1] < _WINDOW:
            raise ValidationError(f"Need >= {_WINDOW} timepoints, got {arr.shape[1]}.")

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        arr = self._as_array(data).astype(np.float32)

        reorder = self._parcel_reorder()
        n_win = arr.shape[1] // _WINDOW
        preprocessing = PreprocessingRecord(
            scaling=Scaling(method="div", scope="global", params={"divisor": _SCALE}),
            normalization=f"BOLD / {_SCALE}",
            channels=ChannelSelection(
                names=[f"A424 parcel {i}" for i in range(_N_PARCELS)],
                count=_N_PARCELS,
                mode="all",
            ),
            windowing=Windowing(
                window_samples=_WINDOW,
                input_samples=arr.shape[1],
                n_windows=n_win,
                discarded_samples=arr.shape[1] - n_win * _WINDOW,
                incomplete="drop",
                duration_s=None,
            ),
            geometry="A424 parcels reordered by Y coordinate (A424_Coordinates.dat)",
            padding="-1 pad to model image_size + 3-channel repeat",
            notes=["input must already be A424-parcellated and per-parcel normalized"],
        ).to_dict()
        cls_tokens = []
        patch_tokens = []
        for i in range(n_win):
            win = arr[:, i * _WINDOW : (i + 1) * _WINDOW]
            win = win[reorder] / _SCALE
            pv = torch.from_numpy(win)[None, None].repeat(1, 3, 1, 1)  # (1, 3, 424, 200)
            pv = self._pad_to_image(pv).to(self._device)
            with torch.no_grad():
                out = model.vit(pixel_values=pv)
            hs = out.last_hidden_state[0]
            cls_tokens.append(hs[0])
            patch_tokens.append(hs[1:].mean(dim=0))

        cls = torch.stack(cls_tokens)
        patches = torch.stack(patch_tokens)
        return {
            "embeddings": cls,
            "cls_tokens": cls,
            "mean_patch_embeddings": patches,
            "shape": list(cls.shape),
            "dtype": str(cls.dtype),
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
            "checkpoint": _SUBFOLDER,
            "n_parcels": _N_PARCELS,
            "window_timepoints": _WINDOW,
            "upstream": "vandijklab/BrainLM",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _checkpoint_ref(self) -> str:
        if self._model_dir is not None:
            ckpt = self._model_dir / "checkpoints" / "checkpoint"
            if ckpt.is_dir():
                return str(ckpt)
        repo = next((a.repository for a in self.manifest.artifacts if a.repository), None)
        if repo is None:
            raise ValidationError(f"Model '{self.manifest.id}' has no checkpoint artifact.")
        return repo

    def _subfolder(self) -> str:
        """Checkpoint subfolder inside the vandijklab/brainlm repo — the 111M
        default or the 650M variant, selected by the manifest version."""
        version = getattr(self.manifest, "version", "") or ""
        if version.startswith("vitmae_"):
            return version
        return _SUBFOLDER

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

    def _parcel_reorder(self) -> np.ndarray:
        if self._reorder is None:
            dat = Path(__file__).parent / "A424_Coordinates.dat"
            coords = np.loadtxt(dat, dtype=np.float32)
            # columns: Index, X, Y, Z — tutorial sorts by the Y column
            self._reorder = np.argsort(coords[:, 2])
        return self._reorder

    def _pad_to_image(self, pv):
        """Pad (3, 424, 200) to the model's image_size with -1, per tutorial."""
        import torch.nn.functional as F

        h, w = self._model.config.image_size
        ph, pw = h - pv.shape[-2], w - pv.shape[-1]
        return F.pad(
            pv,
            (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2),
            "constant",
            -1.0,
        )
