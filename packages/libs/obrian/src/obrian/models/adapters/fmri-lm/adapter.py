"""fMRI-LM stage-1 tokenizer adapter.

Exposes the fMRI→token tokenizer of fMRI-LM (Wei et al., 2025) as an
``encode`` adapter: a 450-ROI parcellated fMRI time series (Schaefer-400 +
Tian-S3 ROI ordering, TR = 2 s) is cut into fixed 160-TR windows,
robust z-scored per ROI (median/IQR estimated from the clip — upstream uses
site-specific ``normalization_params.npz`` medians/IQRs we do not have), and
encoded by the VQ-ViT tokenizer into per-ROI patch embeddings plus VQ code
book indices.

Upstream: https://github.com/yuxiangwei0808/fMRI-LM (research use only);
weights: HF ``stanjsx/fMRI-LM-B-Qwen3-0.6B`` ``vq-contrastive/stage1-tokenizer.pt``.
The stage-2 Qwen3-LM checkpoint is *not* used — this adapter implements the
brain→token direction only.

Note: the released config requests ``attn_mode: flash_attn``; without the
optional ``flash_attn`` package the vendored attention has no fallback, so
the adapter forces ``normal`` (SDPA) attention — numerically equivalent.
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

_N_ROIS = 450  # Schaefer-400 + Tian-S3 (per upstream num_rois)
_WINDOW = 160  # num_timestamp / clip_timepoints
_PATCH = 160  # vit_enc_patch_size == num_timestamp → 1 temporal patch per ROI
_EMB_DIM = 768  # vit_enc_model_size = base
_TOKEN_SIZE = 128
_CODEBOOK_SIZE = 8192
_HF_REPO = "stanjsx/fMRI-LM-B-Qwen3-0.6B"
_CKPT_FILE = "vq-contrastive/stage1-tokenizer.pt"
_CONFIG_FILE = (
    Path(__file__).parents[3] / "vendor" / "fmrilm" / "configs" / "vit_base_p160_newTok.yaml"
)


class FmriLmAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._tokenizer = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from omegaconf import OmegaConf

            from obrian.vendor.fmrilm.quantizers.tokenizer import Tokenizer
        except ImportError as e:
            raise ModelDependencyError(
                "The 'fmri-lm' adapter requires torch, omegaconf and einops. "
                f"{install_hint('fmri-lm')}"
            ) from e

        cfg = OmegaConf.load(_CONFIG_FILE)
        # prepare_tokenizer_config() does this upstream; the yaml omits it.
        cfg.model.image_size = [_N_ROIS, _WINDOW]
        # flash_attn is optional upstream; the vendored attention has no
        # fallback path, so use SDPA attention unconditionally.
        cfg.model.attn_mode = "normal"
        cfg.model.gate_attention = "none"

        tokenizer = Tokenizer(cfg)

        ckpt_path = self._resolve_file("stage1-tokenizer.pt", _CKPT_FILE)
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = _extract_state_dict(checkpoint)
        expected = tokenizer.state_dict()

        # upstream load_tokenizer_state(): the released checkpoints wrap the
        # tokenizer under prefixes like 'quantizer.' / 'module.quantizer.' —
        # try the raw dict plus each stripped prefix and keep the best match.
        candidates = [state]
        for prefix in (
            "quantizer",
            "fmri_model.quantizer",
            "module.quantizer",
            "module.fmri_model.quantizer",
            "tokenizer",
            "module.tokenizer",
        ):
            head = prefix + "."
            if any(k.startswith(head) for k in state):
                candidates.append(
                    {k[len(head) :] if k.startswith(head) else k: v for k, v in state.items()}
                )

        def _score(sd: dict) -> int:
            return sum(k in expected and expected[k].shape == v.shape for k, v in sd.items())

        best = max(candidates, key=_score)
        filtered = {k: v for k, v in best.items() if k in expected and expected[k].shape == v.shape}
        if not filtered:
            raise RuntimeError(
                "fMRI-LM stage-1 checkpoint keys did not match the Tokenizer "
                "state dict — the released file may use a different layout."
            )
        tokenizer.load_state_dict(filtered, strict=False)
        tokenizer.to(device).eval()
        self._tokenizer = tokenizer
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._tokenizer = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "fmri":
            raise ValidationError(f"'fmri-lm' supports fmri only, got '{modality}'.")
        arr = self._as_array(data)
        if arr.ndim != 2 or arr.shape[0] != _N_ROIS:
            raise ValidationError(
                f"fMRI-LM expects a ({_N_ROIS}, n_timepoints) array of "
                "Schaefer-400 + Tian-S3 parcellated BOLD timeseries, "
                f"got shape {arr.shape}."
            )
        if arr.shape[1] < _WINDOW:
            raise ValidationError(
                f"Need >= {_WINDOW} timepoints for one window, got {arr.shape[1]}."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        tok = self._require_model()
        torch = self._torch
        arr = self._as_array(data).astype(np.float32)

        # upstream contract: robust per-ROI normalisation (median/IQR)
        arr = _robust_zscore(arr)

        n_win = arr.shape[1] // _WINDOW
        windowed = np.stack(
            [arr[:, i * _WINDOW : (i + 1) * _WINDOW] for i in range(n_win)], axis=0
        )  # (n_win, 450, 160)

        with torch.no_grad():
            x = torch.from_numpy(windowed).to(self._device)
            features, _z, z_quantized, result = tok.encode(x)

        # features: (B, width=768, num_patches=450); indices: (B, 450)
        feats = features.float().cpu().numpy()
        pooled = feats.mean(axis=-1)  # (n_win, 768)
        indices = result["min_encoding_indices"].reshape(n_win, -1).cpu().numpy()
        emb = torch.from_numpy(pooled).to(self._device)

        return {
            "embeddings": emb,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": str(emb.device),
            "codebook_indices": indices.astype(np.int64),
            "preprocessing": PreprocessingRecord(
                scaling=Scaling(method="robust_zscore", scope="per_channel", params={}),
                normalization=(
                    "per-ROI median/IQR robust z-score "
                    "(upstream norm='robust'; site params estimated from clip)"
                ),
                channels=ChannelSelection(
                    names=["Schaefer-400 + Tian-S3 (450 ROIs, upstream ordering)"],
                    count=_N_ROIS,
                    mode="all",
                ),
                windowing=Windowing(
                    window_samples=_WINDOW,
                    input_samples=arr.shape[1],
                    n_windows=n_win,
                    discarded_samples=arr.shape[1] - n_win * _WINDOW,
                    incomplete="drop",
                    duration_s=_WINDOW * 2.0,
                ),
                geometry="450 ROIs = Schaefer-400 + Tian-S3",
                padding="none",
                notes=[
                    "expects TR=2.0 s; other TRs are not resampled",
                    "ROI order must be the upstream Schaefer-400+Tian-S3 ordering",
                    "stage-1 VQ tokenizer only; stage-2 Qwen3 LM not included",
                    "attn_mode forced to 'normal' (SDPA) — flash_attn optional upstream",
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
            "checkpoint": _CKPT_FILE,
            "n_rois": _N_ROIS,
            "window_timepoints": _WINDOW,
            "token_size": _TOKEN_SIZE,
            "codebook_size": _CODEBOOK_SIZE,
            "tr_s": 2.0,
            "upstream": "yuxiangwei0808/fMRI-LM",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_model(self):
        if self._tokenizer is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._tokenizer

    def _resolve_file(self, pattern: str, hf_filename: str) -> Path:
        """Local model_dir file first, else download from the HF repo."""
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(pattern))
            if hits:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading '{hf_filename}' requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(_HF_REPO, hf_filename))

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


def _robust_zscore(x: np.ndarray) -> np.ndarray:
    """Per-ROI robust z-score (median/IQR) over the time axis.

    Upstream loads site-specific medians/IQRs from ``normalization_params.npz``;
    for arbitrary recordings we estimate them from the clip itself.
    """
    med = np.median(x, axis=-1, keepdims=True)
    q75, q25 = np.percentile(x, [75, 25], axis=-1, keepdims=True)
    iqr = np.maximum(q75 - q25, 1e-6)
    return ((x - med) / iqr).astype(np.float32)


def _extract_state_dict(ckpt: Any) -> dict[str, Any]:
    """Pull the model state dict out of common checkpoint wrappers."""
    if not isinstance(ckpt, dict):
        return {}
    for key in ("model_state_dict", "state_dict", "model"):
        inner = ckpt.get(key)
        if isinstance(inner, dict):
            return inner
    return ckpt
