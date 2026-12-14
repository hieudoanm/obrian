"""Brain-Semantoks adapter (Sam Gijsen et al.; DINO-style fMRI SSL).

Code: github.com/SamGijsen/Brain-Semantoks (Apache-2.0); weights + config +
network map: HF ``SamGijsen/Brain-Semantoks`` (Apache-2.0).

Input contract (from the authors' ``example.ipynb`` + ``config_used.yaml``):
  - concatenated parcellated timeseries ``(457, n_timepoints)`` float array
    (.npy/.npz): Schaefer-400 (7-network ordering!) + Tian-3 (50) +
    Buckner-7 (7) = 457 ROIs, in that order;
  - TR = 2.0 s (0.5 Hz); z-scored per ROI per subject;
  - the encoder consumes fixed 100-TR crops (patch_size 20, target length
    100) — this adapter windows non-overlapping 100-TR segments, drops the
    incomplete tail, and mean-pools the ``cls_avg`` embeddings;
  - ``cls_avg`` = concat(mean patch tokens, global CLS) → 1536-d per window.

Limitations: ROI order must be the upstream 7-network Schaefer ordering —
17-network orderings are *not* interchangeable. Subcortical/cerebellar
atlases cannot be omitted in v1 (no post-tokenizer masking yet). Band-pass
0.01-0.1 Hz filtering is upstream-recommended but not enforced.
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

_N_ROIS = 457  # 400 Schaefer + 50 Tian + 7 Buckner
_WINDOW = 100  # target_signal_length (TRs at 0.5 Hz = 200 s)
_HF_REPO = "SamGijsen/Brain-Semantoks"
_CONFIG_FILE = Path(__file__).parent / "config_used.yaml"


class BrainSemantoksAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            import yaml

            from obrian.vendor.brainsemantoks.simdino import SimDINOModel
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'brainsemantoks' model requires torch, pyyaml and einops. "
                f"{install_hint('brainsemantoks')}"
            ) from e

        cfg = yaml.safe_load(_CONFIG_FILE.read_text())
        model_cfg = cfg["model"]
        data_cfg = cfg["data"]
        dino_cfg = cfg["dino"]
        ssl_cfg = cfg["ssl"]

        atlas_names, atlas_network_counts, total_rois = [], [], 0
        for atlas_type in ("schaefer", "tian", "buckner"):
            atlas_name = data_cfg.get(f"{atlas_type}_atlas")
            if atlas_name is not None:
                atlas_names.append(atlas_name)
                atlas_network_counts.append(data_cfg[f"{atlas_type}_networks"])
                total_rois += data_cfg[f"{atlas_type}_rois"]

        embedding_dim = model_cfg["embedding_dim"]
        model = SimDINOModel(
            patch_size=data_cfg["patch_size"],
            do_masking=True,
            target_time_length=data_cfg["target_signal_length"],
            embedding_dim=embedding_dim,
            depth=model_cfg["depth"],
            mlp_dim=int(embedding_dim * 4),
            heads=int(embedding_dim / 64),
            global_pooling=model_cfg["global_pooling"],
            layer_scale_init_value=model_cfg.get("layer_scale_init_value"),
            network_data_path=str(self._resolve_file("network_mapping.npz", "network_mapping.npz")),
            atlas_names=atlas_names,
            projection_hidden_dim=model_cfg["projection_hidden_dim"],
            projection_bottleneck_dim=model_cfg["projection_bottleneck_dim"],
            projection_nlayers=model_cfg["projection_nlayers"],
            base_teacher_momentum=dino_cfg["base_teacher_momentum"],
            coeff=dino_cfg["coeff"],
            mask_loss_weight=ssl_cfg["mask_loss_weight"],
            network_loss_weight=ssl_cfg.get("network_loss_weight", 0.0),
            backbone_type=model_cfg.get("backbone_type", "cnn_tf"),
            max_spatial=data_cfg.get("max_spatial", False),
            min_spatial=data_cfg.get("min_spatial", False),
            total_rois=total_rois,
            atlas_network_counts=atlas_network_counts,
            tokenizer_config=model_cfg.get("tokenizer", {}).get("config"),
            tokenizer_final_norm=model_cfg.get("tokenizer", {}).get("final_norm", "layer"),
        )

        ckpt_path = self._resolve_file(
            "brainsemantoks_ckpt_epoch_100.pth", "brainsemantoks_ckpt_epoch_100.pth"
        )
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state_dict = checkpoint["model_state_dict"]
        if next(iter(state_dict)).startswith("module."):
            state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
        model.to(device).eval()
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
            raise ValidationError(f"'brainsemantoks' supports fmri only, got '{modality}'.")
        arr = self._as_array(data)
        if arr.ndim != 2 or arr.shape[0] != _N_ROIS:
            raise ValidationError(
                f"Brain-Semantoks expects a ({_N_ROIS}, n_timepoints) array of "
                f"Schaefer-400(7n)+Tian-3+Buckner-7 parcellated BOLD timeseries, "
                f"got shape {arr.shape}."
            )
        if arr.shape[1] < _WINDOW:
            raise ValidationError(f"Need >= {_WINDOW} timepoints for one crop, got {arr.shape[1]}.")

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        arr = self._as_array(data).astype(np.float32)

        # upstream contract: per-ROI z-score (per "subject" = this recording)
        mu = arr.mean(axis=1, keepdims=True)
        sd = arr.std(axis=1, keepdims=True)
        arr = (arr - mu) / np.clip(sd, 1e-6, None)

        n_win = arr.shape[1] // _WINDOW
        windowed = np.stack(
            [arr[:, i * _WINDOW : (i + 1) * _WINDOW] for i in range(n_win)], axis=0
        )  # (n_win, 457, 100)

        view = torch.from_numpy(windowed).to(self._device)
        encoder = model.teacher_encoder
        outs = []
        with torch.no_grad():
            for i in range(n_win):
                out = encoder(view[i : i + 1], atlas=0, mask=None)
                avg = out["tokens"][:, 1:].mean(dim=1)
                outs.append(torch.cat([avg, out["global_cls"]], dim=1))
        emb = torch.cat(outs, dim=0)  # (n_win, 1536)

        return {
            "embeddings": emb,
            "cls_avg_embeddings": emb,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": str(emb.device),
            "preprocessing": PreprocessingRecord(
                scaling=Scaling(method="zscore", scope="per_channel", params={}),
                normalization="per-ROI z-score (upstream contract)",
                channels=ChannelSelection(
                    names=[
                        "Schaefer-400 (7-network order)",
                        "Tian-3 subcortical (50)",
                        "Buckner-7 cerebellar (7)",
                    ],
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
                geometry="457 ROIs = Schaefer-400(7n) + Tian-3 + Buckner-7",
                padding="none",
                notes=[
                    "expects TR=2.0 s (0.5 Hz); other TRs are not resampled",
                    "ROI order must be upstream 7-network Schaefer ordering",
                    "band-pass 0.01-0.1 Hz recommended upstream, not enforced",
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
            "checkpoint": "brainsemantoks_ckpt_epoch_100.pth",
            "n_rois": _N_ROIS,
            "window_timepoints": _WINDOW,
            "tr_s": 2.0,
            "upstream": "SamGijsen/Brain-Semantoks",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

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
