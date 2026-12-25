"""HEAR adapter (Chen et al. 2025, arXiv:2510.12515; weights MIT).

HEAR — Heterogeneous Electrode Adaptive Representation — is a LaBraM-derived
transformer pretrained on 8,782 h of EEG spanning 150+ electrode layouts.
Spatial information enters through coordinate-based embeddings and a
pairwise-distance spatial attention bias, so any montage with resolvable
3D electrode positions works without retraining. The backbone is vendored
from the EEG-Arena integration (``models/HEAR``, MIT) under
``obrian/vendor/hear/``; pretrained checkpoints ship inside the upstream
HEAR repository itself (``weights/base/checkpoint.pth``,
``weights/large/checkpoint-49.pth``).

Input contract (EEG-Arena ``datasets/pipelines/hear.py`` + fine-tuning
configs): 200 Hz, 0.1-75 Hz band-pass, 50 Hz notch, voltages scaled to
units of 100 uV (``scale_uv_div100``), 1 s (200-sample) patches, 4 s
(800-sample, 4-patch) windows. Output is the mean-pooled patch-token
embedding per window (200-d).

Channel coordinates are resolved per channel in the upstream coordinate
frame (which is MNE's ``standard_1020`` head frame, verified numerically):
first by name against the MNE montage (with T3/T4/T5/T6 legacy aliases),
then from digitized MNE positions for names the montage does not know.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from obrian.core.exceptions import (
    ModelDependencyError,
    ValidationError,
)
from obrian.core.release import install_hint
from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_PATCH = 200
_WINDOW = 800  # 4 s at 200 Hz -> 4 patches (upstream fine-tuning window)

_VARIANTS = {
    "base": {"depth": 6, "num_heads": 4, "init_values": 0.1},
    "large": {"depth": 12, "num_heads": 8, "init_values": 1e-4},
}

# Legacy 10-20 aliases -> current IFCN names used by MNE's standard_1020.
_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


class HEARAdapter(BraindecodeEegAdapter):
    accept_any_channels = True
    scale_fn = staticmethod(sh.scale_uv_div100)
    scale_name = "V -> 100 uV units (x1e4; EEG-Arena HEAR pipeline scale_uv=100)"
    scale_method = "uv_div100"
    bandpass_hz = (0.1, 75.0)
    notches_hz = [50.0]
    upstream_name = "eeg-arena/hear"

    def __init__(self, model_dir: Path | None = None) -> None:
        super().__init__(model_dir)
        self._montage: dict[str, np.ndarray] | None = None

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import sys

            import torch
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, timm and einops. "
                f"{install_hint('hear')}"
            ) from e
        vendor = Path(__file__).resolve().parents[3] / "vendor" / "hear"
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        import backbone  # noqa: PLC0415 — vendored upstream module

        artifact = next((a for a in self.manifest.artifacts if a.filename), None)
        fname = artifact.filename if artifact is not None else "checkpoint.pth"
        variant = "large" if "49" in Path(fname).stem else "base"
        cfg = _VARIANTS[variant]
        self._weight_name = Path(fname).name

        from functools import partial

        import torch.nn as nn

        model = backbone.NeuralTransformer(
            EEG_size=_WINDOW,
            patch_size=_PATCH,
            in_chans=1,
            out_chans=8,
            num_classes=1000,
            embed_dim=200,
            depth=cfg["depth"],
            num_heads=cfg["num_heads"],
            mlp_ratio=4.0,
            qkv_bias=True,
            qk_norm=partial(nn.LayerNorm, eps=1e-6),
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.1,
            init_values=cfg["init_values"],
            use_abs_pos_emb=True,
            use_rel_pos_bias=True,
            use_mean_pooling=True,
            init_scale=0.001,
        )
        model.record_attn = False

        weight_path = self._resolve_weight()
        ckpt = torch.load(str(weight_path), map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        target = model.state_dict()
        clean = {}
        for key, value in state.items():
            if not isinstance(value, torch.Tensor):
                continue
            for prefix in ("module.", "backbone.", "student."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    break
            if key in target and target[key].shape == value.shape:
                clean[key] = value
        missing = [k for k in target if k not in clean]
        # pos_embed is a non-persistent spatial-encoding buffer recomputed at
        # construction; head.* are fine-tune classifier weights irrelevant for
        # embeddings; attn.q_bias/v_bias are zero-initialized parameters that
        # pretraining never used (qkv_bias=False upstream) — a zero bias is
        # functionally identical to no bias; fc_norm is absent from the
        # pretraining checkpoint upstream as well, so the upstream fine-tuning
        # loader leaves it at the identity initialisation too.
        tolerated = {"pos_embed", "electrode_coords"} | {
            k
            for k in missing
            if k.startswith(("head.", "fc_norm.")) or k.endswith(("q_bias", "v_bias"))
        }
        bad = [k for k in missing if k not in tolerated]
        if bad:
            raise ValidationError(f"HEAR checkpoint mismatch, missing: {bad[:8]}")
        model.load_state_dict(clean, strict=False)
        model.to(device).eval()
        model.sfreq = 200.0
        model.n_times = _WINDOW
        model.n_chans = None
        self._model = model
        self._torch = torch
        self._device = device

    # -- inference ---------------------------------------------------------

    def _forward(self, model, batch, ch_names, locs=None):
        coords = self._channel_coords(ch_names, locs)
        torch = self._torch
        x = batch
        b, c, t = x.shape
        patches = t // _PATCH
        x = x.reshape(b, c, patches, _PATCH)
        coord_t = torch.as_tensor(coords, dtype=x.dtype, device=x.device)
        tokens = model.forward_features(x, input_coords=coord_t, return_all_tokens=True)
        return tokens[:, 1:].mean(dim=1)

    # -- helpers -----------------------------------------------------------

    def _channel_coords(self, ch_names, locs) -> np.ndarray:
        montage = self._standard_montage()
        coords = np.zeros((len(ch_names), 3), dtype=np.float32)
        missing: list[str] = []
        for i, name in enumerate(ch_names):
            key = str(name).strip()
            pos = montage.get(key)
            if pos is None:
                pos = montage.get(key.upper())
            if pos is None and key.upper() in _ALIASES:
                pos = montage.get(_ALIASES[key.upper()])
            if pos is None and locs is not None and i < len(locs):
                loc = np.asarray(locs[i], dtype=np.float64)[:3]
                if np.isfinite(loc).all() and np.abs(loc).sum() > 1e-9:
                    pos = loc
            if pos is None:
                missing.append(key)
            else:
                coords[i] = pos
        if missing:
            raise ValidationError(
                f"'{self.manifest.id}' could not resolve 3D coordinates for channels "
                f"{missing[:8]}{'...' if len(missing) > 8 else ''} — HEAR needs standard "
                "10-05 names or digitized electrode positions in the recording."
            )
        return coords

    def _standard_montage(self) -> dict[str, np.ndarray]:
        if self._montage is None:
            try:
                import mne
            except ImportError as e:
                raise ModelDependencyError(
                    f"Channel-name coordinate lookup requires mne. {install_hint('hear')}"
                ) from e
            pos = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
            self._montage = {name: np.asarray(p, dtype=np.float32) for name, p in pos.items()}
        return self._montage

    def _resolve_weight(self) -> Path:
        name = getattr(self, "_weight_name", "checkpoint.pth")
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(name))
            if hits:
                return hits[0]
        raise ValidationError(
            f"HEAR weight file '{name}' not found under {self._model_dir}. "
            f"Run `obrian pull {self.manifest.id}` first."
        )
