"""SwiFT adapter (Transconnectome, Apache-2.0 — Swin 4D transformer for fMRI).

SwiFT (Kim et al., ICLR 2024) is the pure-transformer predecessor of
NeuroSTORM: a 4D shifted-window transformer contrastively pretrained on
task-fMRI volumes. The checkpoint exposed here is the official contrastive
type-1 pretrained encoder mirrored inside the NeuroSTORM Hugging Face repo
(``pretraining/pt_swift_contrastive_type1.ckpt``); the architecture is the
upstream ``swin4d_transformer_ver7.py`` vendored unmodified except for the
two ``torch.cuda.nvtx`` calls removed in ``patchembedding.py`` (they raise on
non-CUDA builds) — Apache-2.0, see ``obrian/vendor/swift/LICENSE``.

The encoder output contract mirrors the NeuroSTORM adapter: the volume is
patchified to ``(16, 16, 16, 20)`` tokens and run through four stages without
any masking or contrastive head; the final ``(2, 2, 2, 20)`` token grid is
mean-pooled to a 288-d embedding per 20-frame clip. ``norm.weight/bias`` are
absent from the checkpoint because the upstream ``forward`` never applies
that layer (it is commented out upstream) — identity-initialised weights are
functionally irrelevant. The ``output_head`` contrastive projection is not
part of the embedding path.

Input contract identical to NeuroSTORM's (``datasets/fmri_datasets.py`` +
``preprocessing_volume.py`` — same authors, same pipeline):
  * ``(96, 96, 96, T)`` float32 volume in upstream ``[H, W, D, T]`` order;
    ``(T, 96, 96, 96)`` is also accepted and transposed.
  * Non-overlapping 20-frame clips; a shorter tail is dropped.
  * Foreground (nonzero) voxels z-normalised per volume, background set to
    the foreground minimum.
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
_HF_REPO = "zxcvb20001/NeuroSTORM"
_WEIGHT_FILE = "pretraining/pt_swift_contrastive_type1.ckpt"


class SwiftAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | str | None = None) -> None:
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.swift.swin4d_transformer_ver7 import SwinTransformer4D
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'swift' model requires torch, einops and monai. {install_hint('swift')}"
            ) from e

        ckpt = self._checkpoint_path()
        raw = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = raw.get("state_dict", raw)
        sd = {k[len("model.") :] if k.startswith("model.") else k: v for k, v in sd.items()}
        sd = {k: v for k, v in sd.items() if not k.startswith("output_head.")}

        model = SwinTransformer4D(
            img_size=[96, 96, 96, 20],
            in_chans=1,
            embed_dim=36,
            window_size=[4, 4, 4, 4],
            first_window_size=[4, 4, 4, 4],
            patch_size=[6, 6, 6, 1],
            depths=[2, 2, 6, 2],
            num_heads=[3, 6, 12, 24],
            c_multiplier=2,
            last_layer_full_MSA=True,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.0,
            use_checkpoint=False,
            spatial_dims=4,
            downsample="mergingv2",
        )
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # norm.{weight,bias} are absent because the upstream forward never
        # applies that layer (commented out upstream) — identity init is
        # functionally irrelevant; anything else is a real mismatch.
        bad_missing = [k for k in missing if not k.startswith("norm.")]
        if bad_missing or unexpected:
            raise ValidationError(
                f"SwiFT checkpoint mismatch, missing: {bad_missing[:6]}, "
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
            raise ValidationError(f"'swift' supports fmri only, got '{modality}'.")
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
        vol = _foreground_znorm(vol)  # upstream preprocessing_volume.py recipe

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
                h = model(x)  # (1, C, 2, 2, 2, 20)
                emb = h.mean(dim=(2, 3, 4, 5)).squeeze(0)
                embeddings.append(emb.float().cpu().numpy())

        emb = np.stack(embeddings).astype(np.float32)

        preprocessing = PreprocessingRecord(
            scaling=Scaling(method="zscore", scope="global"),
            normalization="foreground (nonzero) voxel z-norm per volume; "
            "background set to foreground min (upstream preprocessing_volume.py)",
            channels=ChannelSelection(names=["volume"], count=1, mode="default"),
            windowing=Windowing(
                window_samples=_CLIP,
                input_samples=vol.shape[-1],
                n_windows=n_clips,
                discarded_samples=vol.shape[-1] - used,
                incomplete="drop",
            ),
            notes=[
                "input: 96x96x96xT volume (2mm iso, ~0.8s TR, middle-96 crop upstream)",
                "contrastive-pretrained encoder features, mean-pooled 288-d per 20-frame clip",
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
            "checkpoint": _WEIGHT_FILE,
            "embedding_dim": 288,
            "grid": list(_IMG),
            "clip_frames": _CLIP,
            "upstream": "Transconnectome/SwiFT",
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
            f"'swift' expects a (96, 96, 96, T) fMRI volume "
            f"(.npy or from_array), got shape {arr.shape}."
        )

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            hits = [
                p
                for p in sorted(self._model_dir.rglob("*"))
                if p.name == Path(_WEIGHT_FILE).name or p.suffix in (".ckpt", ".pt", ".pth")
            ]
            if hits:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading '{_WEIGHT_FILE}' requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(_HF_REPO, _WEIGHT_FILE))


def _foreground_znorm(vol: np.ndarray) -> np.ndarray:
    """Upstream preprocessing_volume.py: z-norm foreground voxels, set
    background to the foreground minimum."""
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
