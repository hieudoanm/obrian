"""BrainPro adapter (Yi Ding et al., NeurIPS 2026; dycs/BrainPro-V1).

Process-conditioned EEG foundation model: a shared encoder plus three
process-specific encoders (affective/motor/other) trained with masked
reconstruction and a representation-separation loss. OBrian exposes the
*shared* encoder (``encoders[-1]``) — the general-purpose representation used
by every downstream task.

Code vendored from github.com/yi-ding-cs/BrainPro ``BrainPro_v1.py``
(CBCR License 1.0, non-commercial — see vendor/NOTICE); weights
huggingface.co/dycs/BrainPro-V1 ``brainpro-base.pth`` (~224 MB).

Input contract (upstream ``BrainPro_v1.py`` docstring + BCIC-IV-2a recipe):
  * ``(B, C, T)`` float EEG at **200 Hz**, channel rows in ``channel_names``
    order; only channels present in the 64-name predefined 10-10 montage are
    used (unrecognized names are dropped upstream via ``channel_idx == 0``).
  * Preprocessing: per-channel mean-centering, 0.1-70 Hz band-pass, resample
    to 200 Hz, then ``data / 100`` where data is in microvolts — i.e. OBrian
    volts input is scaled by ``1e6 / 100`` (``_shared.scale_uv_div100``).
  * Windows of ``n_times`` samples (multiple of 20, <= 2000); we use 1000
    (5 s -> 50 temporal tokens of 20 samples).

Embedding: shared-encoder tokens ``(B, 50, 64)`` after positional embedding +
transformer context, mean-pooled over tokens -> ``(n_windows, 64)``.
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

_SFREQ = 200.0
_WIN = 1000  # 5 s at 200 Hz -> 50 tokens (patch_step=20)
_BAND = (0.1, 70.0)  # upstream BCIC-IV-2a recipe
_HF_REPO = "dycs/BrainPro-V1"
_WEIGHT_FILE = "brainpro-base.pth"
_N_TIMES = _WIN
_TOKEN_DIM = 64


class BrainproAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | str | None = None) -> None:
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.brainpro import brainpro_v1 as bp
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'brainpro' model requires torch, numpy and einops. {install_hint('models')}"
            ) from e
        model = bp.BrainPro(
            channel_names=list(bp.predefined_channels),
            n_times=_N_TIMES,
            n_classes=1,
            branch=0,
            mode="mean",
            checkpoint=str(self._checkpoint_path()),
            checkpoint_kind="pretrained",
        )
        model.to(device).eval()
        self._model = model
        self._bp = bp
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._bp = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "eeg":
            raise ValidationError(f"'brainpro' supports eeg only, got '{modality}'.")
        arr, names, _ = self._eeg(data, {})
        if arr.shape[1] == 0:
            raise ValidationError("Recording has no time points.")
        recognized = [n for n in names if n.upper() in _bp_names()]
        if not recognized:
            raise ValidationError(
                "No channels match BrainPro's predefined 10-10 montage "
                f"(e.g. FP1, F3, C3, P3, O1). Got: {names[:8]}."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch

        arr, names, sfreq = self._eeg(data, kwargs)
        n_ch, n_times = arr.shape

        applied_resample = abs(sfreq - _SFREQ) > 0.5
        if applied_resample:
            arr = sh.resample(arr, sfreq, _SFREQ)
            n_times = arr.shape[1]
        # Upstream recipe order: mean-center -> band-pass -> resample to 200 Hz.
        # We resample first (same effective result for linear filtering at the
        # target rate), then band-pass and mean-center per channel.
        arr = arr - arr.mean(axis=1, keepdims=True)
        arr = sh.bandpass(arr, _SFREQ, *_BAND)
        arr = sh.scale_uv_div100(arr)  # volts -> uV / 100

        n_times = arr.shape[1]
        n_win = n_times // _WIN
        kept = n_times - n_win * _WIN
        if n_win == 0:
            raise ValidationError(
                f"Recording too short: need >= {_WIN} samples at {_SFREQ:g} Hz "
                f"(after resampling), got {n_times}."
            )
        preprocessing = PreprocessingRecord(
            resampling=Resampling(
                from_hz=sfreq,
                to_hz=_SFREQ,
                method="scipy.signal.resample" if applied_resample else None,
                applied=applied_resample,
            ),
            scaling=Scaling(method="custom", scope="per_channel"),
            normalization=(
                "per-channel mean-centering, 0.1-70 Hz band-pass, "
                "volts->uV/100 (upstream BCIC-IV-2a recipe)"
            ),
            filters=[{"type": "bandpass", "low": _BAND[0], "high": _BAND[1], "order": 4}],
            channels=ChannelSelection(
                names=names,
                count=n_ch,
                mode="explicit" if kwargs.get("channels") else "all",
            ),
            windowing=Windowing(
                window_samples=_WIN,
                input_samples=n_times,
                n_windows=n_win,
                discarded_samples=kept,
                incomplete="drop",
            ),
            notes=[
                "200 Hz is the upstream rate; windows of 1000 samples (5 s) -> 50 tokens",
                "channels outside the 64-name predefined montage are dropped upstream",
                "embedding is the mean over shared-encoder tokens of each window",
            ],
        ).to_dict()

        # Restrict to recognized channels; the model maps names -> montage
        # indices itself via the helpers below.
        keep = [i for i, n in enumerate(names) if n.upper() in _bp_names()]
        arr = arr[keep]
        names = [names[i] for i in keep]

        embeddings = []
        model.eval()
        bp = self._bp
        with torch.inference_mode():
            # channel_idx/area_idx are +1-shifted montage/group indices for our
            # channel subset; select_useful_data drops rows whose channel
            # index is 0 (channels outside the predefined montage).
            cidx, aidx = _channel_region_indices(bp, names)
            cidx_t = torch.tensor(cidx, dtype=torch.long, device=self._device)
            aidx_t = torch.tensor(aidx, dtype=torch.long, device=self._device)

            for i in range(n_win):
                sig = arr[:, i * _WIN : (i + 1) * _WIN]
                x = torch.tensor(sig[None], dtype=torch.float32, device=self._device)
                used_x, used_c, used_a = model.select_useful_data(x, cidx_t, aidx_t)
                if used_x.shape[1] == 0:
                    continue
                encoder = model.encoders[-1]  # shared/general encoder
                tokens = encoder.forward_features(used_x, used_c, used_a)
                tokens = encoder.forward_context(tokens)
                emb = tokens.mean(dim=1)[0]  # (64,)
                embeddings.append(emb.float().cpu())

        if not embeddings:
            raise ValidationError("No usable windows or recognized channels.")
        emb = torch.stack(embeddings).numpy()
        return {
            "embeddings": emb,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": str(next(model.parameters()).device),
            "preprocessing": preprocessing,
        }

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "checkpoint": _WEIGHT_FILE,
            "embedding_dim": _TOKEN_DIM,
            "window_samples": _WIN,
            "sampling_rate": _SFREQ,
            "upstream": "yi-ding-cs/BrainPro",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            hits = [p for p in sorted(self._model_dir.rglob("*")) if p.suffix == ".pth"]
            if hits:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading '{_WEIGHT_FILE}' requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(_HF_REPO, _WEIGHT_FILE))

    @staticmethod
    def _eeg(data: BrainRecording, kwargs: dict[str, Any]) -> tuple[np.ndarray, list[str], float]:
        """Return (C, T) float32 array, channel names, sfreq."""
        if data.source_path is not None or isinstance(data.data, (str, Path)):
            path = data.source_path or Path(data.data)
            if path.suffix in (".npy", ".npz"):
                arr = BrainproAdapter._as_array(data)
                names = list(data.channel_names)
                if names and len(names) != arr.shape[0]:
                    raise ValidationError(
                        f"channel_names has {len(names)} entries but data has "
                        f"{arr.shape[0]} channels."
                    )
                return arr, names, sh.require_sfreq(data.sampling_rate, "brainpro")
            raw = sh.read_raw(path, preload=True)
            raw.pick(sh.channel_picks(raw, "eeg"))
            if kwargs.get("channels") is not None:
                idx = sh.select_channels(list(raw.ch_names), kwargs["channels"])
                raw.pick(idx)
            return (
                raw.get_data().astype(np.float32),
                list(raw.ch_names),
                float(raw.info["sfreq"]),
            )
        arr = np.asarray(data.data, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValidationError(f"Expected (channels, samples) EEG, got {arr.shape}.")
        names = list(data.channel_names)
        if names and len(names) != arr.shape[0]:
            raise ValidationError(
                f"channel_names has {len(names)} entries but data has {arr.shape[0]} channels."
            )
        return arr, names, sh.require_sfreq(data.sampling_rate, "brainpro")

    @staticmethod
    def _as_array(data: BrainRecording) -> np.ndarray:
        arr = np.load(data.source_path or data.data, allow_pickle=False)
        if isinstance(arr, np.lib.npyio.NpzFile):
            arr = arr[arr.files[0]]
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValidationError(f"Expected (channels, samples) EEG, got {arr.shape}.")
        return arr


# -- module-level helpers -------------------------------------------------------

_bp_names_cache: frozenset[str] | None = None


def _bp_names() -> frozenset[str]:
    global _bp_names_cache
    if _bp_names_cache is None:
        from obrian.vendor.brainpro import brainpro_v1 as bp

        _bp_names_cache = frozenset(ch.upper() for ch in bp.predefined_channels)
    return _bp_names_cache


def _channel_region_indices(bp, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Upstream generate_channel_group_index for a channel-name subset."""
    cnames, nidx, _ = bp.build_channel_metadata(bp.predefined_channels)
    groups = bp.group_channels_by_name_and_parity(cnames, nidx, bp.predefined_channels)
    cidx, aidx = bp.generate_channel_group_index(
        channel_names=names,
        predefined_channels=bp.predefined_channels,
        group_list=groups,
    )
    return np.asarray(cidx), np.asarray(aidx)
