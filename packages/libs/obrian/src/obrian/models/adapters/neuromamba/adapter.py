"""NeuroMamba adapter (Transconnectome, MIT — NeurIPS 2025 BrainBodyFM).

NeuroMamba (Choi et al.) is a Mamba2 state-space foundation model trained
autoregressively on >50k subjects of 4D whole-brain fMRI (UKB + ABCD + HCP).
A volume is patchified into 6x6x6x2 patches with NeRF-style continuous
positional encoding and processed by 12 Mamba2 blocks in temporal-first
raster order. Three variants ship as GitHub release assets: Small (E128,
1.4M), Base (E192, 3.1M — the paper's main model) and Medium (E256, 5.4M).

Upstream requires the CUDA-only ``mamba_ssm`` package; OBrian substitutes
``obrian.vendor.mamba2_torch.Mamba2Simple`` — the pure-PyTorch
reimplementation of the same selective-scan math already used by the
EEGMamba adapter. The release checkpoints were trained with the Aurora
Mamba2 fork (``headdim=embed_dim`` i.e. n_heads=2, plain ``nn.Conv1d`` conv
path, non-fused scan); the vendored module reproduces exactly that
parameterization — checkpoint key shapes match modulo the ``conv_xBC`` ->
``conv1d`` rename, which the adapter applies. ``fmamba.py`` is vendored with
only the ``mamba_ssm`` import rewritten; the downstream classification heads
reference Mamba v1, which is not vendored (they are not part of the encoder
path). Note upstream's README badge says Apache-2.0 but the bundled LICENSE
file is MIT — the file wins.

Input contract (``preprocessing.py`` + paper, not invented):
  * ``(96, 96, 96, T)`` float32 volume, 2 mm isotropic; ``(T, 96, 96, 96)``
    also accepted and transposed — same convention as NeuroSTORM/SwiFT.
  * Fixed 20-frame clips: the positional grid is baked for T=20
    (pos buffer shape (1, 40960, E) in every release checkpoint), so clips
    are non-overlapping 20-frame windows and the tail is dropped.
  * ``znorm_minback`` preprocessing: foreground (nonzero) voxels z-normalised
    per volume, background set to the foreground minimum — identical recipe
    to the NeuroSTORM/SwiFT pipeline.

Output: mean over the 40960 post-final-norm tokens per clip (embed_dim-d:
128/192/256) — the same full-sequence pooling the upstream ``fmamba_mlp``
downstream head applies.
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

_IMG = (96, 96, 96)
_CLIP = 20

_VARIANTS = {
    # release asset -> (embed_dim, params)
    "1M_E128": {"embed_dim": 128, "file": "1M_E128.pt"},
    "3M_E192": {"embed_dim": 192, "file": "3M_E192.pt"},
    "5M_E256": {"embed_dim": 256, "file": "5M_E256.pt"},
}


class NeuromambaAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | str | None = None) -> None:
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.neuromamba.fmamba import FMamba
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch and einops. "
                f"{install_hint('neuromamba')}"
            ) from e

        weight = self._checkpoint_path()
        variant = next((v for v in _VARIANTS if _VARIANTS[v]["file"] == weight.name), None)
        if variant is None:
            raise ValidationError(f"Unknown NeuroMamba checkpoint file '{weight.name}'.")
        embed_dim = _VARIANTS[variant]["embed_dim"]

        model = FMamba(
            embed_dim=embed_dim,
            num_layers=12,
            d_state=embed_dim // 4,
            d_conv=4,
            expand=2,
            dropout=0.0,
            img_size=(96, 96, 96, 20),
            patch_size=(6, 6, 6, 2),
            learnable_pos_projection=False,
            learnable_x_projection=True,
            pe_method="nerf",
            calc_loss_without_background=False,
            input_scaling_method="znorm_minback",
            remove_last_layer=True,
        )
        raw = torch.load(str(weight), map_location="cpu", weights_only=False)
        sd = {
            k.replace("_forward_module.model.", "").replace("conv_xBC.", "conv1d."): v
            for k, v in raw.items()
        }
        sd = {k: v for k, v in sd.items() if not k.startswith("output_layer.")}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise ValidationError(
                f"NeuroMamba checkpoint mismatch, missing: {list(missing)[:6]}, "
                f"unexpected: {list(unexpected)[:6]}"
            )
        model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self._model = model
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "fmri":
            raise ValidationError(f"'{self.manifest.id}' supports fmri only, got '{modality}'.")
        vol = self._as_volume(data)
        if vol.shape[-1] < _CLIP:
            raise ValidationError(
                f"Recording too short: need >= {_CLIP} frames for one clip, got {vol.shape[-1]}."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        self._require_loaded()
        torch = self._torch

        vol = self._as_volume(data)
        vol = _znorm_minback(vol)  # upstream input_scaling_method recipe

        n_clips = vol.shape[-1] // _CLIP
        used = n_clips * _CLIP
        embeddings = []
        model = self._model
        with torch.inference_mode():
            for i in range(n_clips):
                clip = vol[..., i * _CLIP : (i + 1) * _CLIP]
                x = torch.tensor(
                    clip[None, None], dtype=torch.float32, device=self._device
                )  # (1, 1, 96, 96, 96, 20)
                h = model(x)  # (1, 40960, E) post-final-norm tokens
                emb = h.mean(dim=1).squeeze(0)
                embeddings.append(emb.float().cpu().numpy())

        emb = np.stack(embeddings).astype(np.float32)

        preprocessing = PreprocessingRecord(
            scaling=Scaling(method="zscore", scope="global"),
            normalization="foreground (nonzero) voxel z-norm per volume; "
            "background set to foreground min (znorm_minback)",
            channels=ChannelSelection(names=["volume"], count=1, mode="default"),
            windowing=Windowing(
                window_samples=_CLIP,
                input_samples=vol.shape[-1],
                n_windows=n_clips,
                discarded_samples=vol.shape[-1] - used,
                incomplete="drop",
            ),
            notes=[
                "input: 96x96x96xT volume (2mm iso); fixed 20-frame clips "
                "(positional grid is baked for T=20 in the release checkpoints)",
                "autoregressive Mamba2 encoder; embedding = mean over the 40960 "
                "post-final-norm tokens per clip",
            ],
        ).to_dict()

        return {
            "embeddings": emb,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": str(self._device),
            "preprocessing": preprocessing,
        }

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "grid": list(_IMG),
            "clip_frames": _CLIP,
            "upstream": "Transconnectome/NeuroMamba",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_loaded(self) -> None:
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")

    @staticmethod
    def _as_volume(data: BrainRecording) -> np.ndarray:
        """Return a (96, 96, 96, T) float32 volume (H, W, D, T order)."""
        d = data.data
        if data.source_path is not None or isinstance(d, (str, Path)):
            path = data.source_path or Path(d)
            if path.suffix == ".npz":
                z = np.load(path)
                d = z[z.files[0]]
            else:
                d = np.load(path)
        arr = np.asarray(d, dtype=np.float32)
        if arr.ndim == 5 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 4 and arr.shape[:3] == _IMG:
            return arr  # already (H, W, D, T)
        if arr.ndim == 4 and arr.shape[1:] == _IMG:
            return np.moveaxis(arr, 0, -1)  # (T, H, W, D) -> (H, W, D, T)
        raise ValidationError(
            f"'neuromamba' expects a (96, 96, 96, T) fMRI volume "
            f"(.npy or from_array), got shape {arr.shape}."
        )

    def _checkpoint_path(self) -> Path:
        names = {v["file"] for v in _VARIANTS.values()}
        if self._model_dir is not None:
            hits = [p for p in sorted(self._model_dir.rglob("*")) if p.name in names]
            if hits:
                return hits[0]
        raise ValidationError(
            f"NeuroMamba checkpoint not found under {self._model_dir}. "
            f"Run `obrian pull {self.manifest.id}` first."
        )


def _znorm_minback(vol: np.ndarray) -> np.ndarray:
    """Upstream znorm_minback: z-norm foreground voxels, background set to
    the foreground minimum (same recipe as preprocessing_volume.py)."""
    fg = np.any(vol != 0, axis=-1)  # (96,96,96) spatial foreground mask
    if not fg.any():
        return vol.astype(np.float32)
    vals = vol[fg]
    mean = float(vals.mean())
    std = float(vals.std())
    if std <= 0:
        return vol.astype(np.float32)
    out = ((vol - mean) / std).astype(np.float32)
    out[~fg] = float(out[fg].min())
    return out
