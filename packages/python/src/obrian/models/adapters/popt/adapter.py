"""PopT (PopulationTransformer) adapter — braindecode port of Chau et al. 2024.

Intracranial (sEEG/iEEG) population model. PopT does not encode raw signals:
each electrode is represented by a frozen per-channel foundation-model
feature — here the released BrainBERT ``stft`` embedding (768-d) — and a
Transformer aggregates across the electrode population with spatial position
encodings built from integer coordinates.

Pipeline per 1 s window (BrainBERT's native window at 2048 Hz):
  ieeg recording -> resample 2048 Hz -> per-electrode BrainBERT(n_chans=1)
  -> (n_electrodes, 768) features -> PopulationTransformer -> CLS embedding,
  mean-pooled over windows.

Upstream coordinates are Brain Treebank integer (left, inferior, posterior)
indices; arbitrary MNE ``loc`` positions (head-frame metres) are converted to
relative millimetre indices — a documented deviation, since the pretrained
position table was fit to the upstream coordinate space.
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
    Resampling,
    Scaling,
    Windowing,
)
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.adapters import _shared as sh
from obrian.models.base import BaseModelAdapter

_BB_REPO = "braindecode/brainbert-pretrained"
_POPT_REPO = "braindecode/popt-pretrained"
_SFREQ = 2048.0
_WINDOW = 2048  # 1 s at 2048 Hz (BrainBERT native)
_MAX_WINDOWS = 120  # bound BrainBERT forwards on long recordings


class PoptAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._brainbert = None
        self._popt = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import braindecode.models as bd_models
            import torch
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'popt' adapter requires braindecode>=2.1. {install_hint('braindecode')}"
            ) from e
        self._brainbert = bd_models.BrainBERT.from_pretrained(_BB_REPO)
        self._brainbert.to(device).eval()
        for p in self._brainbert.parameters():
            p.requires_grad_(False)
        self._popt = bd_models.PopulationTransformer.from_pretrained(_POPT_REPO)
        self._popt.to(device).eval()
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._brainbert = None
        self._popt = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "ieeg":
            raise ValidationError(f"'popt' supports ieeg only, got '{modality}'.")
        sh.recording_info(data, "ieeg")

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        bb = self._require_bb()
        popt = self._require_popt()
        torch = self._torch

        arr, ch_names, sfreq, locs = sh.extract_eeg_locs(
            data, kwargs, None, kind="ieeg", model_id=self.manifest.id
        )
        applied_resample = sfreq != _SFREQ
        if applied_resample:
            arr = sh.resample(arr, sfreq, _SFREQ)

        windows = sh.window(arr, _WINDOW)
        if not windows:
            raise ValidationError(
                f"Recording too short: need >= {_WINDOW} samples "
                f"({_WINDOW / _SFREQ:.1f} s at {_SFREQ:.0f} Hz)."
            )
        if len(windows) > _MAX_WINDOWS:
            idx = np.linspace(0, len(windows) - 1, _MAX_WINDOWS).round().astype(int)
            windows = [windows[i] for i in idx]

        coords = _coords_tensor(locs, len(ch_names), torch, self._device)

        embs = []
        with torch.no_grad():
            for w in windows:
                # (n_electrodes, 1, n_times): each electrode through BrainBERT
                # independently -> one 768-d feature per electrode.
                x = torch.from_numpy(w[:, None, :]).to(self._device)
                feats = bb(x, return_features=True)["features"]  # (n_elec, 768)
                popt_in = feats.unsqueeze(0)  # (1, n_elec, 768)
                coords_b = coords.unsqueeze(0) if coords.dim() == 2 else coords
                out = popt(popt_in, coords=coords_b, return_features=True)
                embs.append(out["features"].float().cpu().numpy()[0])
        emb = np.mean(np.stack(embs), axis=0)  # (hidden_dim,)
        emb_t = torch.from_numpy(emb).to(self._device)

        return {
            "embeddings": emb_t,
            "shape": list(emb_t.shape),
            "dtype": str(emb_t.dtype),
            "device": str(emb_t.device),
            "preprocessing": PreprocessingRecord(
                resampling=Resampling(
                    from_hz=sfreq,
                    to_hz=_SFREQ,
                    method="scipy.signal.resample" if applied_resample else None,
                    applied=applied_resample,
                ),
                scaling=Scaling(method="none", scope="none"),
                normalization="BrainBERT STFT z-score computed inside the model",
                channels=ChannelSelection(
                    names=ch_names,
                    count=len(ch_names),
                    mode="explicit" if kwargs.get("channels") else "default",
                ),
                windowing=Windowing(
                    window_samples=_WINDOW,
                    input_samples=arr.shape[1],
                    n_windows=len(windows),
                    discarded_samples=arr.shape[1] - len(windows) * _WINDOW,
                    incomplete="drop",
                    duration_s=_WINDOW / _SFREQ,
                ),
                geometry=(
                    "electrode coords -> relative-mm integer indices "
                    "(upstream uses Brain Treebank integer coords)"
                ),
                padding="none",
                notes=[
                    "two-stage: per-electrode BrainBERT stft features -> PopT CLS",
                    "coordinates are a documented deviation from the upstream "
                    "Brain Treebank integer space",
                    f"windows evenly subsampled to <= {_MAX_WINDOWS}",
                    "embeddings mean-pooled over 1 s windows",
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
            "feature_extractor": _BB_REPO,
            "n_times": 768,
            "hidden_dim": 512,
            "upstream": "Chau et al. 2024 PopT + braindecode conversion",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_bb(self):
        if self._brainbert is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._brainbert

    def _require_popt(self):
        if self._popt is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._popt


def _coords_tensor(locs: list[np.ndarray] | None, n_chans: int, torch, device: str):
    """Integer (n_chans, 3) coords for PopT.

    MNE ``loc`` head-frame positions (metres) -> relative millimetre indices
    shifted so each axis minimum is 0 (upstream coords are non-negative).
    Missing/non-finite locs fall back to sequential indices, matching the
    upstream no-coordinates behaviour.
    """
    if (
        locs is None
        or len(locs) != n_chans
        or not all(np.isfinite(np.asarray(loc)).all() for loc in locs)
    ):
        coords = np.tile(np.arange(n_chans, dtype=np.int64)[:, None], (1, 3))
    else:
        xyz = np.stack([np.asarray(loc, dtype=np.float64) for loc in locs])[:, :3]
        mm = np.rint(xyz * 1000.0).astype(np.int64)
        mm = mm - mm.min(axis=0, keepdims=True)
        coords = np.clip(mm, 0, 4999)
    return torch.from_numpy(coords).to(device)
