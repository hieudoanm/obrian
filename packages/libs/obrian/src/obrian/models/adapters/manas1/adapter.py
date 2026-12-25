"""MANAS-1 adapters (MannasAI/pratibha-1-small-40M, pratibha-1-medium-400M).

EEG foundation model (masked-autoencoder transformer), Apache-2.0. The
upstream ``trust_remote_code`` module is vendored under
``obrian/vendor/manas1/`` and instantiated directly.

Input contract (model card): float32 ``[batch, channels, samples]`` at
200 Hz, at least 200 samples per window; electrode positions
``[batch, channels, 3]`` in centimetres, same channel order. The model does
not filter, resample or normalize internally — the adapter resamples to
200 Hz and z-scores each channel within each window (the card's recipe).

Positions come from the checkpoint's ``electrode_positions`` name table
(config.json); channels missing from the table fall back to the recording's
MNE ``loc[:3]`` head coordinates (metres -> cm), and channels with neither
are rejected.

Output: ``[batch, patches, channels, hidden]`` token grid, mean-pooled over
patches and channels to ``(windows, hidden)``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from obrian.core.exceptions import (
    ModelDependencyError,
    ValidationError,
)
from obrian.core.release import install_hint
from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_WINDOW_samples = 2000  # 10 s at 200 Hz


def _window_zscore(w: np.ndarray) -> np.ndarray:
    mu = w.mean(axis=-1, keepdims=True)
    sd = w.std(axis=-1, keepdims=True, ddof=1)
    sd[sd == 0] = 1.0
    return ((w - mu) / sd).astype(np.float32)


class Manas1Adapter(BraindecodeEegAdapter):
    """Shared MANAS-1 encoder; subclasses set ``hf_repo``/``hf_filename``."""

    hf_repo: str = ""
    modality = "eeg"
    accept_any_channels = True
    window_samples: int = _WINDOW_samples
    scale_fn = staticmethod(sh.scale_none)
    scale_name = "none (per-channel z-score applied per window)"
    scale_method = "none"
    upstream_name = "mannasai/manas-1"

    def __init__(self, model_dir: Path | None = None) -> None:
        super().__init__(model_dir)
        self._pos_table: dict[str, np.ndarray] = {}

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from safetensors.torch import load_file
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, transformers and "
                f"safetensors. {install_hint('manas1')}"
            ) from e
        from obrian.vendor.manas1.modeling_manas1 import Manas1Config, Manas1Model

        cfg_path = self._resolve("config.json")
        raw = json.loads(cfg_path.read_text())
        keep = {
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "patch_size",
            "patch_stride",
            "sampling_rate",
            "electrode_positions",
        }
        cfg = Manas1Config(**{k: v for k, v in raw.items() if k in keep})
        model = Manas1Model(cfg)
        weight_path = self._resolve("model.safetensors")
        state = {k: v for k, v in load_file(str(weight_path)).items() if k != "__metadata__"}
        missing, unexpected = model.load_state_dict(state, strict=False)
        encoder_only = all(k.startswith(("decoder.", "aux_")) for k in missing) and not unexpected
        if not encoder_only:
            raise ValidationError(
                f"MANAS-1 checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
            )
        model.to(device).eval()
        # Attributes the shared EEG pipeline reads off the model object.
        model.sfreq = float(cfg.sampling_rate)
        model.n_times = self.window_samples
        model.n_chans = None
        self._pos_table = {
            str(k).upper(): np.asarray(v, dtype=np.float32) * 100.0
            for k, v in (cfg.electrode_positions or {}).items()
        }
        self._model = model
        self._torch = torch
        self._device = device

    # -- inference ---------------------------------------------------------

    window_fn = staticmethod(_window_zscore)

    def _forward(self, model, batch, ch_names, locs=None):
        positions = self._positions(ch_names, locs, batch.shape[1]).to(batch.device)
        positions = positions.unsqueeze(0).expand(batch.shape[0], -1, -1)
        out = model(batch, positions)  # (B, patches, channels, hidden)
        return out.mean(dim=(1, 2))

    def _positions(self, ch_names: list[str], locs: list[np.ndarray] | None, n_ch: int):
        if len(ch_names) != n_ch:
            raise ValidationError(
                f"'{self.manifest.id}' got {n_ch} data channels but {len(ch_names)} names."
            )
        rows = []
        for i, name in enumerate(ch_names):
            pos = self._pos_table.get(str(name).strip().upper())
            if pos is None and locs is not None and i < len(locs):
                loc = np.asarray(locs[i], dtype=np.float32)[:3]
                if np.isfinite(loc).all() and np.abs(loc).max() > 1e-8:
                    pos = loc * 100.0  # MNE loc[:3] is metres -> cm
            if pos is None:
                raise ValidationError(
                    f"'{self.manifest.id}' has no electrode position for channel "
                    f"'{name}': the name is absent from the checkpoint table and "
                    "the recording carries no MNE channel location."
                )
            rows.append(pos)
        return self._torch.as_tensor(np.stack(rows), dtype=self._torch.float32)

    # -- helpers -------------------------------------------------------------

    def _resolve(self, name: str) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(name))
            if hits:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading '{name}' requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(self.hf_repo, name))


class Pratibha1SmallAdapter(Manas1Adapter):
    hf_repo = "MannasAI/pratibha-1-small-40M"
    upstream_name = "mannasai/pratibha-1-small-40M"


class Pratibha1MediumAdapter(Manas1Adapter):
    hf_repo = "MannasAI/pratibha-1-medium-400M"
    upstream_name = "mannasai/pratibha-1-medium-400M"
