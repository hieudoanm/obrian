"""Omni-fMRI adapter (OneMore1/Omni-fMRI, ICML 2026).

Atlas-free fMRI foundation model: an adaptive-patch 3-D Vision Transformer
MAE over ``(40, 96, 96, 96)`` inputs where the 40 channels are consecutive
fMRI frames. OBrian exposes the encoder CLS token (768-d) per 40-frame clip,
following the upstream ``extract_feat.py`` protocol:

  ``patch_tokenizer`` (importance-guided adaptive patching, ``method='std'``,
  ``thresholds=[0.23]``, ``num_scales=2``) -> ``mixed_patch``
  (TokenizedZeroConvPatchAttn3D) -> ``forward_features`` -> last-layer
  sequence -> token 0 (CLS).

Code vendored from github.com/OneMore1/Omni-fMRI ``src/models/``
(vision_transformer.py, patch_embed_3d.py, patch_tokenizer_3d.py,
vit_components.py, entropy_utils_3d.py); ``entropy_utils_3d.py`` has four
heavy imports (torchvision/cv2/PIL/nibabel) wrapped in try/except — they are
only used by code paths this adapter never calls. Weights:
huggingface.co/OneMore1/Omni-fMRI ``checkpoint.pth`` (~1.9 GB).

Input contract: ``(96, 96, 96, T)`` volume (``[D, H, W, T]`` — same layout as
NeuroSTORM); consecutive non-overlapping 40-frame clips (``input_seq_len=40``
upstream); clips shorter than 40 frames are zero-padded (upstream
``--pad-short``). ``(40, 96, 96, 96)`` channel-first layout is also accepted.
"""

from __future__ import annotations

from functools import partial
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
_FRAMES = 40
_HF_REPO = "OneMore1/Omni-fMRI"
_WEIGHT_FILE = "checkpoint.pth"


class OmnifmriAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | str | None = None) -> None:
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._backbone = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            import torch.nn as nn

            from obrian.vendor.omnifmri.patch_embed_3d import (
                TokenizedZeroConvPatchAttn3D,
            )
            from obrian.vendor.omnifmri.vision_transformer import VisionTransformer
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'omnifmri' model requires torch, timm and einops. {install_hint('models')}"
            ) from e

        ckpt = self._checkpoint_path()
        raw = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = raw.get("model_state_dict", raw.get("state_dict", raw))
        sd = {
            k[len("encoder.") :] if k.startswith("encoder.") else k: v
            for k, v in sd.items()
            if k.startswith("encoder.")
        }

        backbone = VisionTransformer(
            img_size=(96, 96, 96),
            patch_size=(4, 4, 4),
            in_chans=_FRAMES,
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4.0,
            qkv_bias=True,
            qk_norm=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.1,
            num_scales=2,
            thresholds=[0.23],
            method="std",
            downstream=False,
            gate_attention="elementwise",
            mixed_patch_embed=TokenizedZeroConvPatchAttn3D,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )
        missing, unexpected = backbone.load_state_dict(sd, strict=False)
        if unexpected:
            raise ValidationError(
                f"Omni-fMRI checkpoint has {len(unexpected)} unexpected keys "
                f"(e.g. {unexpected[:3]}); architecture mismatch?"
            )

        backbone.to(device).eval()
        for p in backbone.parameters():
            p.requires_grad_(False)

        self._backbone = backbone
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._backbone = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "fmri":
            raise ValidationError(f"'omnifmri' supports fmri only, got '{modality}'.")
        vol = self._as_volume(data)
        if vol.shape[-1] < 1:
            raise ValidationError("Empty recording.")

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        self._require_loaded()
        torch = self._torch

        vol = self._as_volume(data)
        n_frames = vol.shape[-1]
        n_win = max(1, int(np.ceil(n_frames / _FRAMES)))
        padded = n_win * _FRAMES > n_frames
        if padded:
            vol = np.concatenate(
                [vol, np.zeros((*vol.shape[:3], n_win * _FRAMES - n_frames), np.float32)],
                axis=-1,
            )

        embeddings = []
        backbone = self._backbone
        for i in range(n_win):
            clip = vol[..., i * _FRAMES : (i + 1) * _FRAMES]
            # (D,H,W,T) -> (1, T=40, D, H, W): channels are frames upstream
            x = torch.from_numpy(np.ascontiguousarray(np.transpose(clip, (3, 0, 1, 2))))[None].to(
                self._device, torch.float32
            )
            cls = self._cls_token(backbone, x)
            embeddings.append(cls)

        emb = np.stack(embeddings).astype(np.float32)

        preprocessing = PreprocessingRecord(
            scaling=Scaling(method="none", scope="none"),
            normalization="raw voxel values; adaptive patching thresholds "
            "operate on per-patch std (method='std')",
            channels=ChannelSelection(names=["volume"], count=1, mode="default"),
            windowing=Windowing(
                window_samples=_FRAMES,
                input_samples=n_frames,
                n_windows=n_win,
                discarded_samples=0,
                incomplete="pad" if padded else "drop",
            ),
            notes=[
                "input: 96x96x96xT volume; 40 consecutive frames per clip "
                "(channels = frames upstream)",
                "embedding = final-layer CLS token (768-d) via upstream extract_feat.py protocol",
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
            "embedding_dim": 768,
            "grid": list(_IMG),
            "clip_frames": _FRAMES,
            "upstream": "OneMore1/Omni-fMRI",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_loaded(self) -> None:
        if self._backbone is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")

    @staticmethod
    def _as_volume(data: BrainRecording) -> np.ndarray:
        """Return a (96, 96, 96, T) float32 volume (D, H, W, T order)."""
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
            return arr  # (D, H, W, T)
        if arr.ndim == 4 and arr.shape[1:] == _IMG:
            return np.moveaxis(arr, 0, -1)  # (T, D, H, W) -> (D, H, W, T)
        if arr.ndim == 4 and arr.shape[0] == _FRAMES and arr.shape[1:] == _IMG:
            return arr  # (40, 96,96,96) channel-first single clip
        raise ValidationError(
            f"'omnifmri' expects a (96, 96, 96, T) fMRI volume "
            f"(.npy/.npz or from_array), got shape {arr.shape}."
        )

    @staticmethod
    def _cls_token(backbone, x: Any) -> Any:
        """extract_feat.py protocol: tokenizer -> mixed_patch -> last-layer CLS."""
        import torch

        input_dict = backbone.patch_tokenizer(x)
        current_img_size = x.shape[2:]
        tokens, _, _, _, _ = backbone.mixed_patch(
            x,
            backbone.pos_embed,
            input_dict,
            current_img_size=current_img_size,
        )
        seqlens = torch.as_tensor(input_dict["seqlens"], device=x.device, dtype=torch.long)
        arange = torch.arange(tokens.shape[1], device=x.device).unsqueeze(0)
        valid_mask = arange < seqlens.unsqueeze(1)
        tokens_packed = tokens[valid_mask]
        cu_seqlens = torch.cat(
            [
                torch.zeros(1, device=x.device, dtype=torch.int32),
                seqlens.cumsum(0, dtype=torch.int32),
            ]
        ).contiguous()
        max_seqlen = int(seqlens.max().item())
        layer_outputs = backbone.forward_features(
            tokens_packed, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen
        )
        last_tokens = layer_outputs[-1]
        seq_len = int(seqlens[0].item())
        return last_tokens[:seq_len][0].detach().float().cpu().numpy()

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            hits = [
                p
                for p in sorted(self._model_dir.rglob("*"))
                if p.name == _WEIGHT_FILE or p.suffix in (".ckpt", ".pt", ".pth")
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
