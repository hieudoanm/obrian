"""PhysioWave-T adapter (ForeverBlue/PhysioWave, EEG C1 MoE encoder).

EEG only, canonical route ``E19_256``: channels map by name onto the 19-slot
10-20 montage (empty slots zero-filled and masked; unmapped channels dropped,
recorded in provenance). Signal chain in ``preprocess.py`` mirrors the
authors' spec: V->µV, detrend, 60 Hz notch, 0.5 Hz high-pass, polyphase
resample to 256 Hz, 4 s windows, per-window z-score clipped ±20 sigma.

Weights: ``ForeverBlue/EEG`` ``pretrain_eeg_c1_moe_best.pth`` (Apache-2.0);
``weights.py`` remaps route-bound tensors into downstream module names — the
smaller ``eeg_c1_encoder.pth`` export lacks them and would leave the frontend
random. Model code vendored under ``obrian.vendor.physiowave_c1`` (MIT).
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
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.adapters import _shared as sh
from obrian.models.adapters.physiowave_t import preprocess as pp
from obrian.models.adapters.physiowave_t import weights as wt
from obrian.models.base import BaseModelAdapter

_ROUTE = "E19_256"


class PhysioWaveTAdapter(BaseModelAdapter):
    """PhysioWave-T EEG C1 encoder -> [n_windows, 512] features."""

    modality = "eeg"

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._meta_ids = None
        self._slots: list[str] = []
        self._normalize = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from huggingface_hub import hf_hub_download

            from obrian.vendor.physiowave_c1.channel_embedding import (
                normalize_channel_name,
            )
            from obrian.vendor.physiowave_c1.physiowave.eeg_c1.downstream import (
                EEGC1Downstream,
            )
            from obrian.vendor.physiowave_c1.physiowave.eeg_c1.routes import (
                ROUTES,
                SLOTS_19,
            )
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, "
                "huggingface_hub, PyWavelets and scipy. "
                f"{install_hint('physiowave-t')}"
            ) from e
        artifact = next((a for a in self.manifest.artifacts if a.repository), None)
        if artifact is None:
            raise ValidationError(f"Model '{self.manifest.id}' has no checkpoint artifact.")
        filename = artifact.filename or pp.DEFAULT_FILENAME
        path = self._local_checkpoint(artifact.name, filename)
        if path is None:
            path = hf_hub_download(
                repo_id=artifact.repository,
                filename=filename,
                revision=artifact.revision,
            )
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = wt.build_model(EEGC1Downstream, ROUTES, SLOTS_19, ck)
        wt.load_state(model, ck.get("model", ck))
        ids, _ = EEGC1Downstream.ids_for(list(SLOTS_19))
        self._meta_ids = torch.as_tensor(ids, dtype=torch.long)
        self._slots = list(SLOTS_19)
        self._normalize = normalize_channel_name
        model.to(device).eval()
        self._model = model
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._meta_ids = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != self.modality:
            raise ValidationError(f"'{self.manifest.id}' supports eeg only, got '{modality}'.")
        sh.recording_info(data, "eeg")

    # -- inference ----------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch

        arr, ch_names, sfreq, _ = sh.extract_eeg_locs(data, kwargs, None, kind="eeg")
        arr = pp.detrend((arr * 1e6).astype(np.float64))  # volts -> µV
        arr = pp.notch(arr, sfreq)
        arr = pp.highpass(arr, sfreq)
        arr = pp.polyphase_resample(arr, sfreq)

        slots, valid, matched, dropped, missing = pp.map_to_slots(
            arr, ch_names, self._slots, self._normalize
        )
        n_win = slots.shape[1] // pp.WINDOW
        if n_win < 1:
            raise ValidationError(
                f"Recording too short: need >= {pp.WINDOW} samples at "
                f"{pp.TARGET_SFREQ} Hz (4.0 s after resampling)."
            )
        windows = np.stack(
            [slots[:, i * pp.WINDOW : (i + 1) * pp.WINDOW] for i in range(n_win)]
        ).astype(np.float32)
        windows = pp.zscore_clip_windows(windows, valid)

        batch = torch.from_numpy(windows).to(self._device)
        meta = {
            "channel_ids": self._meta_ids.to(self._device),
            "valid_channel_mask": torch.as_tensor(valid, dtype=torch.bool).to(self._device),
        }
        with torch.no_grad():
            out = model(batch, meta)
            emb = out["features"] if isinstance(out, dict) else out
        emb = emb.float().cpu().numpy()

        return {
            "embeddings": emb,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": str(next(model.parameters()).device),
            "preprocessing": pp.preprocessing_record(
                sfreq=sfreq,
                ch_names=ch_names,
                explicit_channels=bool(kwargs.get("channels")),
                n_samples=slots.shape[1],
                n_windows=n_win,
                matched=matched,
                dropped=dropped,
                missing=missing,
            ),
        }

    def get_info(self) -> dict[str, Any]:
        m = self._model
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "sfreq": pp.TARGET_SFREQ if m else None,
            "n_chans": pp.N_CHANNELS,
            "n_times": pp.WINDOW,
            "upstream": "physiowave/eeg_c1",
        }

    # -- helpers -------------------------------------------------------------

    def _local_checkpoint(self, artifact_name: str, filename: str) -> Path | None:
        if self._model_dir is None:
            return None
        path = self._model_dir / "checkpoints" / artifact_name / filename
        return path if path.is_file() else None

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model
