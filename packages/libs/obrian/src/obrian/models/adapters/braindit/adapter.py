"""Brain-DiT adapter (REDMAO4869/Brain-DiT, MICCAI 2026).

Universal multi-state fMRI foundation model: a metadata-conditioned Diffusion
Transformer (DiT) over ROI time series treated as a 2-D latent map
``(1, ROI=424, T=40)``. OBrian exposes the Stage-3 feature-extraction
protocol: add noise at a fixed timestep, run the denoiser, capture intermediate
block tokens, mean-pool per layer.

Code vendored from github.com/REDMAO4869/Brain-DiT ``core/diffusion/``
(model_dit.py, cond_encoder.py, diffusion_schedule.py — no licence file in
the repo; declared ``other``); weights huggingface.co/BrainDiT/BrainDiT
``BrainDit_424.pt`` (~3.7 GB).

Input contract (``downstream/datasets.py`` + ``stage3_raw_general.yaml``):
  * ``(T, ROI)`` ROI time series with ``roi_dim=424`` (atlas AA424),
    ``seq_len=40`` TRs per clip, ``zscore: false`` — raw values.
    OBrian supplies ``(ROI, T)`` arrays; the adapter transposes per window.
  * Each clip is exactly ``seq_len=40`` TRs (upstream ``fix_length_time_first``,
    ``pad_mode=zeros``, ``strict_seq_len=True``); here we emit non-overlapping
    40-TR clips and zero-pad a short tail once.
  * Repetition time is not pinned upstream (time is a latent-map axis); the
    adapter does not resample.

Embedding: ``extract_features`` protocol — ``q_sample`` at ``timestep=100``,
``cond=None`` (null conditioning), capture layers ``[-4, -2, -1]``, mean-pool
each layer's tokens and concatenate -> ``(n_windows, 3*d_model)``.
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

_ROIS = 424
_SEQ_LEN = 40
_TIMESTEP = 100
_CAPTURE_LAYERS = (-4, -2, -1)
_HF_REPO = "BrainDiT/BrainDiT"
_WEIGHT_FILE = "BrainDit_424.pt"


class BrainditAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | str | None = None) -> None:
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._dit = None
        self._cond = None
        self._schedule = None
        self._torch = None
        self._device = "cpu"
        self._d_model = None

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.braindit.cond_encoder import CondEncoder
            from obrian.vendor.braindit.diffusion_schedule import DiffusionSchedule
            from obrian.vendor.braindit.model_dit import DiTDenoiser
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'braindit' model requires torch and numpy. {install_hint('models')}"
            ) from e

        ckpt = self._checkpoint_path()
        raw = torch.load(ckpt, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict) or not all(
            k in raw for k in ("dit", "cond_encoder", "config")
        ):
            raise ValidationError(
                f"Brain-DiT checkpoint {ckpt.name} lacks 'dit'/'cond_encoder'/'config' keys."
            )
        cfg1 = raw["config"]

        diff_cfg = cfg1.get("diffusion", {})
        schedule = DiffusionSchedule.create(
            num_steps=int(diff_cfg.get("num_steps", 1000)),
            schedule=str(diff_cfg.get("schedule", "cosine")),
            device=torch.device("cpu"),
        )

        dit_cfg = cfg1.get("dit", {})
        cond_cfg = cfg1.get("condition", {})
        head_w = raw["dit"]["head.weight"]
        d_model = int(head_w.shape[1])
        patch_size = int(dit_cfg.get("patch_size", 4))
        in_channels = int(head_w.shape[0] // (patch_size * patch_size))

        dit = DiTDenoiser(
            in_channels=in_channels,
            patch_size=patch_size,
            d_model=int(dit_cfg.get("d_model", d_model)),
            depth=int(dit_cfg.get("depth", 8)),
            num_heads=int(dit_cfg.get("num_heads", 8)),
            mlp_ratio=float(dit_cfg.get("mlp_ratio", 4.0)),
            dropout=float(dit_cfg.get("dropout", 0.0)),
            d_cond=int(cond_cfg.get("cond_dim", dit_cfg.get("d_cond", 256))),
            pos_embed=str(dit_cfg.get("pos_embed", "sincos")),
            max_h=int(dit_cfg.get("max_h", 256)),
            max_w=int(dit_cfg.get("max_w", 256)),
        )
        dit.load_state_dict(raw["dit"], strict=True)

        tabular_dim = int(cond_cfg.get("tabular_dim", 0))
        cond_state = raw.get("cond_encoder", {})
        if tabular_dim <= 0 and "tabular_net.0.weight" in cond_state:
            tabular_dim = int(cond_state["tabular_net.0.weight"].shape[1])
        cond = CondEncoder(
            d_cond=int(cond_cfg.get("cond_dim", dit_cfg.get("d_cond", 256))),
            tabular_dim=tabular_dim,
            use_null_embedding=bool(cond_cfg.get("use_null_embedding", True)),
        )
        cond.load_state_dict(raw["cond_encoder"], strict=True)

        dit.to(device).eval()
        cond.to(device).eval()
        for p in list(dit.parameters()) + list(cond.parameters()):
            p.requires_grad_(False)

        self._dit = dit
        self._cond = cond
        self._schedule = schedule.to(device=device)
        self._torch = torch
        self._device = device
        self._d_model = int(dit_cfg.get("d_model", d_model))
        self._pred_type = str(diff_cfg.get("pred_type", "v"))
        self._num_steps = int(diff_cfg.get("num_steps", 1000))

    def unload(self) -> None:
        self._dit = None
        self._cond = None
        self._schedule = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "fmri":
            raise ValidationError(f"'braindit' supports fmri only, got '{modality}'.")
        arr = self._as_array(data)
        if arr.shape[0] != _ROIS:
            raise ValidationError(
                f"'braindit' expects {_ROIS} ROI channels (AA424 atlas), got {arr.shape[0]}."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        self._require_loaded()
        arr = self._as_array(data)
        names = list(data.channel_names)
        n_roi, n_times = arr.shape
        if n_roi != _ROIS:
            raise ValidationError(
                f"'braindit' expects {_ROIS} ROI channels (AA424 atlas), got {n_roi}."
            )

        n_win = max(1, n_times // _SEQ_LEN)
        used = min(n_times, n_win * _SEQ_LEN)
        arr = arr[:, :used]
        # Each clip is exactly seq_len=40 TRs (upstream fix_length_time_first).
        windows = []
        for i in range(n_win):
            w = arr[:, i * _SEQ_LEN : (i + 1) * _SEQ_LEN]
            if w.shape[1] < _SEQ_LEN:
                pad = np.zeros((_ROIS, _SEQ_LEN - w.shape[1]), dtype=np.float32)
                w = np.concatenate([w, pad], axis=1)
            windows.append(w.T)  # (T, ROI) as upstream npy layout
        x = np.stack(windows).astype(np.float32)  # (B, T=40, ROI=424)

        preprocessing = PreprocessingRecord(
            scaling=Scaling(method="none", scope="none"),
            normalization="raw ROI values (upstream zscore: false)",
            channels=ChannelSelection(
                names=names or [f"roi_{i}" for i in range(n_roi)],
                count=n_roi,
                mode="explicit" if kwargs.get("channels") else "all",
            ),
            windowing=Windowing(
                window_samples=_SEQ_LEN,
                input_samples=n_times,
                n_windows=n_win,
                discarded_samples=n_times - used,
                incomplete="pad" if used < n_times else "drop",
            ),
            notes=[
                "424-ROI AA424 atlas time series; 40-TR clips (TR unspecified upstream)",
                "embedding = concat of mean-pooled DiT tokens at layers -4,-2,-1 "
                f"after q_sample noise t={_TIMESTEP}",
                "null (unconditional) metadata conditioning",
            ],
        ).to_dict()

        embeddings = self._extract(x)
        return {
            "embeddings": embeddings,
            "shape": list(embeddings.shape),
            "dtype": str(embeddings.dtype),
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
            "embedding_dim": None if self._d_model is None else 3 * self._d_model,
            "d_model": self._d_model,
            "n_rois": _ROIS,
            "window_samples": _SEQ_LEN,
            "upstream": "REDMAO4869/Brain-DiT",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_loaded(self) -> None:
        if self._dit is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")

    def _extract(self, x: np.ndarray) -> np.ndarray:
        """Stage-3 raw feature protocol: noise -> DiT -> pooled layer tokens."""
        torch = self._torch
        b = x.shape[0]
        # (B,T,N) -> (B,1,N,T) latent map
        x0 = torch.tensor(x, dtype=torch.float32, device=self._device)
        x0 = x0.permute(0, 2, 1).unsqueeze(1).contiguous()

        t_vec = torch.full((b,), _TIMESTEP, device=self._device, dtype=torch.int64)
        gen = torch.Generator(device=self._device)
        gen.manual_seed(0)
        eps = torch.randn(x0.shape, device=self._device, dtype=x0.dtype, generator=gen)
        xt = self._schedule.q_sample(x0, t_vec, eps)

        y_c = self._cond.encode(batch_size=b, device=self._device, dtype=xt.dtype, cond=None)

        layers = [li if li >= 0 else self._dit.depth + li for li in _CAPTURE_LAYERS]
        with torch.inference_mode():
            out = self._dit(xt, t_vec, y_c, return_hiddens=True, capture_layers=layers)
        hiddens = out.hiddens
        feats = [hiddens[li].mean(dim=1) for li in layers]  # (B, d_model) each
        return torch.cat(feats, dim=1).float().cpu().numpy()

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            hits = [
                p
                for p in sorted(self._model_dir.rglob("*"))
                if p.name == _WEIGHT_FILE or p.suffix in (".pt", ".pth", ".ckpt")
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

    @staticmethod
    def _as_array(data: BrainRecording) -> np.ndarray:
        """Return a (roi, time) float32 array.

        OBrian fMRI convention is ``(ROI, T)`` ``.npy``; upstream Brain-DiT
        samples are ``(T, ROI=424)`` npy, which is auto-transposed when the
        shapes are unambiguous.
        """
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
        if arr.ndim == 2 and arr.shape[0] != _ROIS and arr.shape[1] == _ROIS:
            arr = arr.T
        if arr.ndim != 2:
            raise ValidationError(f"Expected (roi, time) fMRI series, got {arr.shape}.")
        return arr
