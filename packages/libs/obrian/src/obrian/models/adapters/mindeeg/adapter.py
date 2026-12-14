"""MIND-EEG adapter (OrangeP0P/mind-eeg 2026; code MIT, weights CC BY-NC 4.0).

MIND — Masked modeling with INtegrated Decomposition — is a transformer EEG
encoder pretrained with masked reconstruction; the encoder models endpoint
geometry (mono- and bipolar channels resolved to electrode positions on a
shared 95 mm head sphere, with a montage fallback chain covering standard
10-20/10-10/10-5, biosemi, easycap and EGI systems) plus temporal RoPE, so
any montage with resolvable electrode names works with one set of weights.
Four sizes (tiny/small/base/large) share one architecture family. Code
vendored under ``obrian/vendor/mindeeg/`` unmodified; checkpoints on
Hugging Face (``OrangeJuicy/mind-eeg``, ``mind-<variant>.safetensors``).

Input contract (upstream README + examples): 200 Hz EEG, 0.5-99.5 Hz
band-pass, per-channel z-score over the whole recording clipped to
[-15, 15] (``scale_zscore_clip15`` — scale-invariant, so input units do
not matter), 4 s (800-sample) windows. Only complete 200-sample patches
are encoded (patch stride 180). Output is the learned-query
attention-pooled embedding (upstream ``pooling="last"`` default) per
window — 384-d (tiny/small), 512-d (base) or 640-d (large).
"""

from __future__ import annotations

from pathlib import Path

from obrian.core.exceptions import (
    ModelDependencyError,
    ValidationError,
)
from obrian.core.release import install_hint
from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_WINDOW = 800  # 4 s at 200 Hz (upstream example window)
_VARIANTS = ("tiny", "small", "base", "large")


class MINDEEGAdapter(BraindecodeEegAdapter):
    accept_any_channels = True
    scale_fn = staticmethod(sh.scale_zscore_clip15)
    scale_name = "per-channel z-score over the recording, clipped to +/-15 (upstream preprocessing)"
    scale_method = "zscore_clip15"
    scale_scope = "per_channel"
    bandpass_hz = (0.5, 99.5)
    upstream_name = "orangep0p/mind-eeg"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.mindeeg import MIND
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, einops and safetensors. "
                f"{install_hint('mind-eeg')}"
            ) from e
        artifact = next((a for a in self.manifest.artifacts if a.filename), None)
        fname = artifact.filename if artifact is not None else "mind-base.safetensors"
        variant = Path(fname).stem.removeprefix("mind-")
        if variant not in _VARIANTS:
            raise ValidationError(
                f"MIND-EEG weight file '{fname}' does not name a known variant "
                f"({', '.join(_VARIANTS)})."
            )
        self._weight_name = Path(fname).name
        model = MIND.from_pretrained(self._resolve_weight(), variant=variant)
        model.to(device).eval()
        model.sfreq = 200.0
        model.n_times = _WINDOW
        model.n_chans = None
        self._model = model
        self._torch = torch
        self._device = device

    # -- inference ---------------------------------------------------------

    def _forward(self, model, batch, ch_names, locs=None):
        return model.extract_features(batch.float(), ch_names, pooling="last")

    def _resolve_weight(self) -> Path:
        name = getattr(self, "_weight_name", "mind-base.safetensors")
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(name))
            if hits:
                return hits[0]
        raise ValidationError(
            f"MIND-EEG weight file '{name}' not found under {self._model_dir}. "
            f"Run `obrian pull {self.manifest.id}` first."
        )
