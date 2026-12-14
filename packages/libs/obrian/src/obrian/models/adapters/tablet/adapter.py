"""TABLeT adapter (CVPR 2026, beotborry/TABLeT).

Voxel-level fMRI foundation model: raw fMRI volumes are tokenised by a
frozen pretrained DC-AE image autoencoder (mit-han-lab/dc-ae-f32c32-in-1.0,
Apache-2.0) — each 96x96 slice along each of the three anatomical axes is
encoded independently to a (32, 3, 3) latent — and the spatiotemporal latent
sequence is processed by a RoPE/GQA transformer encoder (12 layers, 896-d,
14 heads / 2 kv heads) pretrained with masked autoencoding on HCP. Code:
transformer vendored in ``obrian/vendor/tablet/`` (Apache-2.0, one documented
patch splitting the CLS embedding out of the downstream head); DC-AE runs
through diffusers. Weights huggingface.co/beotborry/TABLeT_pretrained
(Apache-2.0).

Input contract (upstream dcae_tokenize.py):
  * 4-D voxel fMRI ``(T, D, H, W)`` with at most 96 slices per spatial axis —
    volumes are symmetrically zero-padded to 96^3, clamped at zero, divided by
    the global maximum and rescaled to [-1, 1], channels replicated x3;
  * every frame is sliced along all three axes and every slice is DC-AE
    encoded — cost is 3 x 96 slice encodings per frame, so inference cost
    scales linearly with the frame count (the dominant cost by far);
  * pretrained at 256 frames per clip (num_tokens 6912 = 256 x 27); RoPE is
    length-flexible so shorter/longer recordings encode, off the pretraining
    distribution — shorter clips are the documented usage.

Encoder output: the CLS token embedding (896-d) — the representation upstream
feeds to every downstream head.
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
from obrian.core.preprocessing import ChannelSelection, PreprocessingRecord, Scaling
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.base import BaseModelAdapter

_HF_REPO = "beotborry/TABLeT_pretrained"
_WEIGHT_FILE = "pytorch_model.bin"
_DCAE_REPO = "mit-han-lab/dc-ae-f32c32-in-1.0-diffusers"
_VOL = 96
_DCAE_BATCH = 96  # one frame-axis per batch


class TabletAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._dcae = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from diffusers import AutoencoderDC

            from obrian.vendor.tablet import TABLeT
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch and diffusers. "
                f"{install_hint('tablet')}"
            ) from e
        model = TABLeT(
            input_feature_size=3072,
            num_tokens=6912,
            num_classes=1,
            num_layers=12,
            num_heads=14,
            num_kv_heads=2,
            d_model=896,
            d_ff=4864,
            dropout=0.0,
            hidden_act="relu",
            norm_type="ln",
            mlp_type="vanilla",
            qk_norm=False,
            input_norm=True,
            out_norm=False,
            feature_norm=True,
        )
        sd = torch.load(self._checkpoint_path(), map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            raise ValidationError(f"TABLeT checkpoint mismatch: missing={missing[:4]}")
        model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self._model = model

        dcae_path = self._dcae_path()
        self._dcae = (
            AutoencoderDC.from_pretrained(str(dcae_path), torch_dtype=torch.float32)
            .to(device)
            .eval()
        )
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._dcae = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "fmri":
            raise ValidationError(f"'{self.manifest.id}' supports fmri only, got '{modality}'.")
        arr = self._as_volume(data)
        if arr.ndim != 4:
            raise ValidationError(
                f"'{self.manifest.id}' expects a 4-D (T, D, H, W) fMRI array, "
                f"got shape {arr.shape}."
            )
        if max(arr.shape[1:]) > _VOL:
            raise ValidationError(
                f"'{self.manifest.id}' volumes pad to {_VOL}^3 — got spatial shape "
                f"{arr.shape[1:]}; resample/crop upstream first."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch

        arr = self._as_volume(data)  # (T, D, H, W) float32
        n_frames = arr.shape[0]

        # upstream dcae_tokenize.py: pad to 96^3, clamp, global-max scale to [-1,1]
        vol = torch.tensor(arr, dtype=torch.float32)
        pads = []
        for axis_len in vol.shape[1:]:
            total = _VOL - axis_len
            front = total // 2 + (1 if total % 2 else 0)
            pads.extend([front, total - front])
        # torch pad expects reversed order (W, H, D)
        vol = torch.nn.functional.pad(vol, (pads[4], pads[5], pads[2], pads[3], pads[0], pads[1]))
        vol = torch.clamp(vol, min=0)
        vmax = vol.max()
        if float(vmax) <= 0:
            raise ValidationError("volume is all-zero after clamping — nothing to encode")
        vol = (vol / vmax - 0.5) * 2.0

        preprocessing = PreprocessingRecord(
            scaling=Scaling(method="global_max_pm1", scope="global"),
            normalization="zero-pad to 96^3, clamp >= 0, divide by global max, rescale "
            "to [-1, 1] (upstream dcae_tokenize.py)",
            channels=ChannelSelection(names=[], count=0, mode="voxel_volume"),
            notes=[
                "every frame is sliced along all 3 anatomical axes and each 96x96 "
                "slice is encoded by the frozen DC-AE image autoencoder — 3x96 "
                "slice encodings per frame dominate inference cost",
                "pretrained at 256 frames/clip; RoPE attention is length-flexible "
                "so other frame counts encode off-distribution",
                "embedding is the 896-d CLS token — the representation upstream "
                "feeds to downstream heads; MAE decoder not part of the release",
                "DC-AE runs through diffusers (Apache-2.0) rather than upstream's "
                "CUDA-pinned environment",
            ],
        ).to_dict()

        latents = torch.zeros(n_frames, 3, _VOL, 32, 3, 3)
        for axis in range(3):
            if axis == 0:
                # (T, D, 3, H, W): replicate to 3 channels, slices along D
                slices = vol.unsqueeze(2).expand(-1, -1, 3, -1, -1)
                slices = slices.reshape(n_frames * _VOL, 3, _VOL, _VOL)
            elif axis == 1:
                slices = vol.unsqueeze(2).expand(-1, -1, 3, -1, -1)  # (T, D, 3, H, W)
                slices = slices.permute(0, 3, 2, 1, 4)  # (T, H, 3, D, W)
                slices = slices.reshape(n_frames * _VOL, 3, _VOL, _VOL)
            else:
                slices = vol.unsqueeze(2).expand(-1, -1, 3, -1, -1)
                slices = slices.permute(0, 4, 2, 1, 3)  # (T, W, 3, D, H)
                slices = slices.reshape(n_frames * _VOL, 3, _VOL, _VOL)

            out = torch.zeros(n_frames * _VOL, 32, 3, 3)
            for i in range(0, slices.shape[0], _DCAE_BATCH):
                chunk = slices[i : i + _DCAE_BATCH].to(self._device)
                with torch.inference_mode():
                    lat = self._dcae.encode(chunk).latent
                out[i : i + _DCAE_BATCH] = lat.cpu().float()
            out = out.reshape(n_frames, _VOL, 32, 3, 3)
            latents[:, axis] = out

        x = latents.unsqueeze(0).to(self._device)  # (1, T, 3, 96, 32, 3, 3)
        with torch.inference_mode():
            cls = model.encode(x)  # (896,)
        emb = cls[0].float().cpu().numpy()[None]

        return {
            "embeddings": emb,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "preprocessing": preprocessing,
            "provenance": {
                "frames": n_frames,
                "dcae_slices_encoded": n_frames * 3 * _VOL,
                "checkpoint": _WEIGHT_FILE,
                "dcae": _DCAE_REPO,
            },
        }

    # -- helpers ----------------------------------------------------------------

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "checkpoint": _WEIGHT_FILE,
            "embedding_dim": 896,
            "upstream": "beotborry/TABLeT",
        }

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    @staticmethod
    def _as_volume(data: BrainRecording) -> np.ndarray:
        """Return a (T, D, H, W) float32 array."""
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
        if arr.ndim == 4:
            return arr
        raise ValidationError(
            f"'tablet' expects a (T, <=96, <=96, <=96) fMRI array "
            f"(.npy or from_array), got shape {arr.shape}."
        )

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            hits = [p for p in sorted(Path(self._model_dir).rglob("*")) if p.name == _WEIGHT_FILE]
            if hits:
                return hits[0]
        raise NotLoadedError(f"checkpoint {_WEIGHT_FILE} not found in {self._model_dir}")

    def _dcae_path(self) -> Path:
        """The DC-AE diffusers directory inside the pulled model dir."""
        if self._model_dir is not None:
            for cand in sorted(Path(self._model_dir).rglob("config.json")):
                if (cand.parent / "diffusion_pytorch_model.safetensors").exists():
                    return cand.parent
        raise NotLoadedError(
            f"DC-AE weights not found under {self._model_dir}/dcae — repull the model"
        )
