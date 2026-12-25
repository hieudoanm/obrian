"""LEAF adapter (Jiang-Muyun/LEAF, CBCR License 1.0).

LEAF (Language-EEG Aligned Foundation Model, CBCR/NTU): a dual-branch
self-supervised tower (BERT-style masked-token branch + GPT-style
next-window branch over a shared CNN patch tokenizer) pretrained on ~2.5k h
of EEG. We expose the pretrained **tower** encoder: 12-layer transformers
over 100-sample (0.5 s) windows at 200 Hz, fixed 65-channel BioSemi-ABC-like
montage with spline interpolation for missing channels.

Input contract (upstream ``leaf_datasets.shared.pipeline`` + README):
200 Hz, 0.1-70 Hz band-pass, robust scaling (global 0.1/99.9-percentile clip
then median/IQR), channel names mapped through the LEAF-ch65 alias policy —
channels outside the policy are dropped before template mapping. Windows of
2000 samples (10 s) produce 20 tokens per branch; both branches' outputs are
concatenated and mean-pooled to 256-d.

Code vendored under ``obrian/vendor/leaf/`` (CBCR License 1.0; montage assets
under ``vendor/leaf/data/``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from obrian.core.exceptions import ModelDependencyError, ValidationError
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_WEIGHT_NAME = "leaf-v1.0-pretrain.ckpt"
_N_TIMES = 2000  # 10 s @ 200 Hz = 20 windows of 100 samples


def _leaf_scale(w: np.ndarray) -> np.ndarray:
    """Upstream pipeline: clip global 0.1/99.9 pct, then median/IQR scale."""
    r1, r2 = np.percentile(w, [0.1, 99.9])
    w = np.clip(w, r1, r2)
    q25, median, q75 = np.percentile(w, [25, 50, 75])
    iqr = q75 - q25
    if iqr == 0:
        iqr = 1.0
    return ((w - median) / iqr).astype(np.float32)


class LeafAdapter(BraindecodeEegAdapter):
    accept_any_channels = True
    scale_fn = staticmethod(_leaf_scale)
    scale_name = "global 0.1/99.9-percentile clip + median/IQR robust scale"
    scale_method = "global_clip_median_iqr"
    scale_scope = "global"
    bandpass_hz = (0.1, 70.0)
    upstream_name = "jiang-muyun/leaf"
    modality = "eeg"

    def __init__(self, model_dir: Path | None = None) -> None:
        super().__init__(model_dir)
        self._unifier = None
        self._name_to_template: dict[str, str] | None = None

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from transformers import PretrainedConfig

            from obrian.vendor.leaf.electrode_unifier import ElectrodeUnifier
            from obrian.vendor.leaf.model import Tower
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, transformers, einops and mne."
            ) from e
        ckpt = self._checkpoint_path()
        config = PretrainedConfig(
            n_channels=65,
            dim_cnn=64,
            ff_scale=4,
            num_heads=8,
            num_layers=12,
            dim_token=256,
            max_seq_len=2000,
            sfreq=200,
            window_len=100,
            dropout=0.1,
            mask_ratio=0.5,
            freq_cutoff_min=1,
            freq_cutoff_max=50,
            freq_cutoff_bandwidth=6,
            num_q=8,
            num_qformer_layers=4,
            text_emb_model_dim=768,
            text_emb_model_name="mpnet-base",
        )
        model = Tower(config)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        model.sfreq = 200.0
        model.n_times = _N_TIMES
        model.n_chans = None
        self._model = model
        self._torch = torch
        self._device = device
        self._unifier = ElectrodeUnifier("LEAF-ch65")
        # upper(alias) -> canonical template electrode name
        self._name_to_template: dict[str, str] = {}
        for tmpl, aliases in self._unifier.policy.items():
            for alias in aliases:
                self._name_to_template.setdefault(alias.upper(), tmpl)

    def unload(self) -> None:
        self._model = None
        self._torch = None
        self._unifier = None
        self._name_to_template = None

    def _forward(self, model, batch, ch_names, locs=None):
        unifier = self._unifier
        name_to_template = self._name_to_template
        if unifier is None or name_to_template is None:
            raise ModelDependencyError("LEAF channel unifier not loaded.")
        keep = [i for i, n in enumerate(ch_names) if str(n).strip().upper() in name_to_template]
        if not keep:
            raise ValidationError(
                f"'{self.manifest.id}' found no channels matching the LEAF-ch65 "
                "alias policy; pass EEG channels with standard 10-10 names."
            )
        # map_trial resolves names via the policy's reverse lookup, so pass
        # canonical template names (each template name is its own alias).
        kept_names = [name_to_template[str(ch_names[i]).strip().upper()] for i in keep]
        x = batch[:, keep, :].detach().cpu().numpy().astype(np.float32)
        mapped = unifier.map_to_template(x, kept_names)  # (W, 65, T)
        xt = self._torch.from_numpy(mapped).to(self._device)
        with self._torch.no_grad():
            tokens = model(xt)  # (W, 2N, 256)
            emb = tokens.mean(dim=1)
        return {"embedding": emb}

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(_WEIGHT_NAME))
            if hits:
                return hits[0]
            hits = [p for p in sorted(self._model_dir.rglob("*.ckpt")) if p.is_file()]
            if hits:
                return hits[0]
        raise ModelDependencyError(
            f"LEAF weights '{_WEIGHT_NAME}' not found in model_dir. "
            "Download the v1.0 GitHub release asset via `obrian pull leaf`."
        )
