"""PhysioWave-T checkpoint loading.

The released ``pretrain_eeg_c1_moe_best.pth`` is a multi-route checkpoint:
per-route wavelet frontends and per-rate patchers/decoders that the
single-route downstream model does not have. ``load_state`` keeps the
E19_256 frontend and 256 Hz patcher (remapped to the downstream module
names), the transferable transformer/channel weights, and reports missing
required groups loudly instead of training from scratch silently.
"""

from __future__ import annotations

from typing import Any

from obrian.core.exceptions import ValidationError
from obrian.models.adapters.physiowave_t import preprocess as pp

_ROUTE = "E19_256"
_RATE = "256"
_REQUIRED = (
    "shared_transformer.",
    "channel_encoder.",
    "channel_to_token.",
    "wavelet_frontend.",
    "patch_embed.",
)


def remap_state_dict(sd: dict[str, Any]) -> dict[str, Any]:
    """Multi-route checkpoint keys -> downstream module names."""
    out: dict[str, Any] = {}
    fe = f"wavelet_frontends.{_ROUTE}."
    pe = f"patch_embed_by_rate.{_RATE}."
    for k, v in sd.items():
        if k.startswith(fe):
            out["wavelet_frontend." + k[len(fe) :]] = v
        elif k.startswith(pe):
            out["patch_embed." + k[len(pe) :]] = v
        else:
            out[k] = v
    return out


def load_state(model, sd: dict[str, Any]) -> None:
    """Shape-checked load; raises ValidationError on missing weight groups."""
    own = model.state_dict()
    remap = {k: v for k, v in remap_state_dict(sd).items() if k in own and own[k].shape == v.shape}
    missing = [p for p in _REQUIRED if not any(k.startswith(p) for k in remap)]
    if missing:
        raise ValidationError(
            f"PhysioWave checkpoint is missing required weights: {missing}. "
            "Re-export with scripts/export_eeg_pretrained_encoder.py --route."
        )
    model.load_state_dict(remap, strict=False)


def build_model(cls, routes, slots_19, ck):
    """EEGC1Downstream on route E19_256, dims from the checkpoint config."""
    cfg = (ck.get("config") or {}).get("model") or {}
    route = routes[_ROUTE]
    return cls(
        in_channels=route.n_channels,
        window_samples=pp.WINDOW,
        sampling_rate=int(route.sampling_rate),
        patch_samples=route.patch_t,
        num_classes=1,
        channel_names=list(slots_19),
        route_id=_ROUTE,
        embed_dim=int(cfg.get("embed_dim", 512)),
        depth=int(cfg.get("depth", 8)),
        num_heads=int(cfg.get("num_heads", 8)),
        mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
        max_level=int(cfg.get("max_level", 3)),
        wave_kernel_size=int(cfg.get("wave_kernel_size", 16)),
        wavelet_names=cfg.get("wavelet_names") or None,
        channel_embed_dim=int(cfg.get("channel_embed_dim", 64)),
        dropout=0.0,
    )
