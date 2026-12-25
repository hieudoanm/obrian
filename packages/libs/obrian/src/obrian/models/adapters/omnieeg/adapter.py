"""OmniEEG adapter (omni-intel/OmniEEG-0.1, CC BY-NC 4.0).

Scalp EEG foundation model with Brain_Atlas shared source-space encoding:
electrode names or 3-D coordinates are mapped through a frozen forward model
into a 166-ROI atlas prior plus MRI-space positions, then a patch tokenizer
(0.5 s patches @ 200 Hz) feeds a 22-layer transformer (d=1024). Any channel
count/montage is accepted because spatial conditioning is per-electrode.

Input contract (upstream ``omnieeg`` package): 200 Hz, non-overlapping
100-sample (0.5 s) patches, per-window per-channel FP64 anchor-centered
z-score with ±15 clamp applied inside the model (``normalize=True``).
Channel layout is resolved from standard 10-05/10-20 names (with clinical
aliases and bipolar midpoints); unresolvable names fall back to MNE head
coordinates (``coords_3d``, auto frame inference). Code vendored under
``obrian/vendor/omnieeg/`` (CC BY-NC 4.0, relative imports rewritten).

Output: masked mean-pooled patch-token embeddings ``(windows, 1024)``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from obrian.core.exceptions import ModelDependencyError, ValidationError
from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_N_TIMES = 800  # 4 s @ 200 Hz = 8 patches of 100 samples


class OmniEEGAdapter(BraindecodeEegAdapter):
    accept_any_channels = True
    scale_fn = staticmethod(sh.scale_none)
    scale_name = "none (model-internal FP64 z-score + ±15 clamp)"
    scale_method = "none"
    upstream_name = "omni-intel/omnieeg"
    modality = "eeg"

    def __init__(self, model_dir: Path | None = None) -> None:
        super().__init__(model_dir)
        self._model = None
        self._torch = None
        self._device = "cpu"

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.omnieeg.modeling import OmniEEG
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch + safetensors."
            ) from e
        if self._model_dir is None:
            raise ModelDependencyError(
                f"OmniEEG weights not found; run `obrian pull {self.manifest.id}`."
            )
        self._model = OmniEEG.from_pretrained(self._assembled_model_dir(), device=device)
        self._model.eval()
        self._torch = torch
        self._device = device
        self._model.sfreq = 200.0
        self._model.n_times = _N_TIMES
        self._model.n_chans = None

    def unload(self) -> None:
        self._model = None
        self._torch = None

    def _assembled_model_dir(self) -> Path:
        """Flat checkpoint layout expected by OmniEEG.from_pretrained().

        OBrian downloads each manifest artifact into its own directory
        (``checkpoints/config``, ``checkpoints/weights``, ...), while the
        upstream loader expects the four files side by side. Assemble that
        view with symlinks (copies only when symlinks are unavailable).
        """
        if self._model_dir is None:
            raise ModelDependencyError(
                f"OmniEEG weights not found; run `obrian pull {self.manifest.id}`."
            )
        root = self._model_dir
        direct = [
            "config.json",
            "model.safetensors",
            "brain_atlas_forward.safetensors",
            "brain_atlas_meta.json",
        ]
        if all((root / name).is_file() for name in direct):
            return root
        sources = {
            "config.json": root / "checkpoints" / "config" / "config.json",
            "model.safetensors": root / "checkpoints" / "weights" / "model.safetensors",
            "brain_atlas_forward.safetensors": root
            / "checkpoints"
            / "brain-atlas-weights"
            / "brain_atlas_forward.safetensors",
            "brain_atlas_meta.json": root
            / "checkpoints"
            / "brain-atlas-meta"
            / "brain_atlas_meta.json",
        }
        missing = [str(path.relative_to(root)) for path in sources.values() if not path.is_file()]
        if missing:
            raise ModelDependencyError(
                "OmniEEG checkpoint files are missing "
                f"({', '.join(missing)}); run `obrian pull {self.manifest.id}` again."
            )
        flat = root / "checkpoints" / "omnieeg-assembled"
        flat.mkdir(parents=True, exist_ok=True)
        for name, src in sources.items():
            dst = flat / name
            if dst.exists() or dst.is_symlink():
                if dst.resolve() == src.resolve():
                    continue
                dst.unlink()
            try:
                dst.symlink_to(src.resolve())
            except OSError:
                shutil.copy2(src, dst)
        return flat

    def _forward(self, model, batch, ch_names, locs=None):
        eeg = batch.to(self._device)
        eeg, normalize, channel_valid_mask = self._normalize_for_device(model, eeg)
        kwargs = self._layout_kwargs(ch_names, locs)
        if channel_valid_mask is not None:
            kwargs["channel_valid_mask"] = channel_valid_mask
        with self._torch.no_grad():
            emb = model.extract_features(eeg, normalize=normalize, pool="mean", **kwargs)
        return {"embedding": emb}

    def _normalize_for_device(self, model, eeg):
        if eeg.device.type != "mps":
            return eeg, True, None

        from obrian.vendor.omnieeg.modeling import normalize_eeg

        patch_size = model.config.patch_size
        token_inputs, channel_valid, time_valid, _ = normalize_eeg(
            eeg.cpu(), patch_size=patch_size, clamp=model.config.clamp_std
        )
        batch_size, n_channels, _ = eeg.shape
        n_patches = time_valid.shape[1]
        normalized = token_inputs.view(batch_size, n_channels, n_patches, patch_size).reshape(
            batch_size, n_channels, n_patches * patch_size
        )
        return (
            normalized.to(eeg.device),
            False,
            channel_valid.to(eeg.device),
        )

    def _layout_kwargs(self, ch_names, locs) -> dict:
        """Prefer standard-montage name resolution; fall back to MNE locs."""
        from obrian.vendor.omnieeg.montage import resolve_channel_positions

        names = [str(n) for n in ch_names]
        try:
            resolve_channel_positions(names, montage="standard_1005", strict=True)
            return {
                "channel_names": names,
                "montage": "standard_1005",
                "coordinate_frame": "auto",
            }
        except Exception:
            pass
        if locs is not None and any(np.linalg.norm(loc[:3]) > 0 for loc in locs):
            coords = np.stack([loc[:3] for loc in locs], axis=0).astype(np.float32)
            return {
                "coords_3d": self._torch.as_tensor(coords).to(self._device),
                "coordinate_frame": "auto",
            }
        raise ValidationError(
            f"'{self.manifest.id}' needs EEG channel names resolvable in the "
            "standard 10-05/10-20 montage or non-zero MNE electrode positions."
        )
