"""LaBraM-at-Scale adapter (Pan-Junyu/LaBraM-at-Scale, MIT).

EEG encoder from the LaBraM-at-Scale release. Three checkpoint families
share the LaBraM architecture at four sizes (base ~6M, large ~53M,
huge ~383M, giant ~2B encoder params): ``atom`` and ``quark`` use the
``scale_0.01`` normalization (the classic LaBraM V -> 100 uV scaling,
implemented by ``scale_uv_div100``); ``molecule`` uses per-channel z-score
clipped to +/-15 (``scale_zscore_clip15`` — scale-invariant). The upstream
``models/labram.py`` is vendored under ``obrian/vendor/labram_at_scale/``
(timm + einops). The variant is selected by the manifest artifact filename
(``<family>/<family>-<size>.safetensors``).

Input contract (manifest.json ``input_contract``): 200 Hz, non-overlapping
200-sample (1 s) patches. Channels are matched
to the canonical 128-name ``standard_1020`` vocabulary by name (unknown
names fall back to slot 1 upstream); channels outside the vocabulary are
dropped. ``input_chans`` positional indices select per-channel position
embeddings; output is ``forward_features(..., return_all_tokens=True)``
with the cls token removed and mean-pooled over channel-patch tokens.

Windows are 10 s (10 patches); longer recordings produce one embedding per
window.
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

_HF_REPO = "Pan-Junyu/LaBraM-at-Scale"
_WEIGHT_FILE = "atom/atom-base.safetensors"
_PATCH = 200
_WINDOW = 2000  # 10 s at 200 Hz -> 10 patches

_CONSTRUCTORS = {
    "base": "labram_base_patch200_200",
    "large": "labram_large_patch200_200",
    "huge": "labram_huge_patch200_200",
    "giant": "labram_giant_patch200_200",
}


class LabramAtScaleAdapter(BraindecodeEegAdapter):
    accept_any_channels = True
    scale_fn = staticmethod(sh.scale_uv_div100)
    scale_name = "V -> 100 uV units (x1e4; at-scale scale_0.01 on uV)"
    scale_method = "uv_div100"
    upstream_name = "pan-junyu/labram-at-scale"

    def __init__(self, model_dir: Path | None = None, weight_file: str = _WEIGHT_FILE) -> None:
        super().__init__(model_dir)
        self._weight_file = weight_file
        self._keep_cache: dict[tuple[str, ...], tuple[list[int], list[str]]] = {}

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import sys

            import torch
            from safetensors.torch import load_file
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, timm, einops and "
                f"safetensors. {install_hint('labram-at-scale')}"
            ) from e
        vendor = Path(__file__).resolve().parents[3] / "vendor" / "labram_at_scale"
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        import labram  # noqa: PLC0415 — vendored upstream module

        artifact = next((a for a in self.manifest.artifacts if a.filename), None)
        if artifact is not None:
            self._weight_file = artifact.filename
        stem = Path(self._weight_file).stem  # "<family>-<size>"
        family, _, size = stem.partition("-")
        constructor = _CONSTRUCTORS.get(size)
        if constructor is None:
            raise ValidationError(
                f"LaBraM-at-Scale weight file '{self._weight_file}' does not name a "
                "known size (base/large/huge/giant)."
            )
        if family == "molecule":
            self.scale_fn = sh.scale_zscore_clip15
            self.scale_name = "per-channel z-score clipped to +/-15 (molecule release)"
            self.scale_method = "zscore_clip15"

        model = getattr(labram, constructor)(init_values=0.1, use_mean_pooling=False)
        weight_path = self._resolve_weight()
        state = {
            k[8:] if k.startswith("student.") else k: v
            for k, v in load_file(str(weight_path)).items()
            if k != "__metadata__"
        }
        state = {
            k: v for k, v in state.items() if not k.startswith(("lm_head.", "projection_head."))
        }
        missing, unexpected = model.load_state_dict(state, strict=False)
        expected_missing = {"head.weight", "head.bias", "logit_scale", "mask_token"}
        bad = [k for k in missing if k not in expected_missing] + [
            k for k in unexpected if k != "mask_token"
        ]
        if bad:
            raise ValidationError(f"LaBraM-at-Scale checkpoint mismatch: {bad[:8]}")
        model.to(device).eval()
        model.sfreq = 200.0
        model.n_times = _WINDOW
        model.n_chans = None
        self._model = model
        self._torch = torch
        self._device = device

    # -- inference ---------------------------------------------------------

    def _forward(self, model, batch, ch_names, locs=None):
        keep, kept_names = self._channel_keep(ch_names, batch.shape[1])
        if not keep:
            raise ValidationError(
                f"'{self.manifest.id}' found no channels in the canonical LaBraM 10-10 vocabulary."
            )
        x = batch[:, keep, :]
        b, c, t = x.shape
        patches = t // _PATCH
        x = x.reshape(b, c, patches, _PATCH)
        input_chans = self._vendored().get_input_chans(kept_names)
        tokens = model.forward_features(x, input_chans=input_chans, return_all_tokens=True)
        return tokens[:, 1:].mean(dim=1)

    # -- helpers -------------------------------------------------------------

    def _vendored(self):
        import sys

        vendor = Path(__file__).resolve().parents[3] / "vendor" / "labram_at_scale"
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        import labram

        return labram

    def _channel_keep(self, ch_names, n_ch):
        key = tuple(str(n).strip().upper() for n in ch_names)
        if key not in self._keep_cache:
            labram = self._vendored()
            vocab = {n.upper() for n in labram.standard_1020}
            keep = [i for i, n in enumerate(ch_names) if str(n).strip().upper() in vocab]
            names = [str(ch_names[i]) for i in keep]
            if len(keep) != n_ch:
                raise ValidationError(
                    f"'{self.manifest.id}' channel/name mismatch: {n_ch} data "
                    f"channels vs {len(ch_names)} names."
                )
            self._keep_cache[key] = (keep, names)
        return self._keep_cache[key]

    def _resolve_weight(self) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(Path(self._weight_file).name))
            if hits:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading weights requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(_HF_REPO, self._weight_file))
