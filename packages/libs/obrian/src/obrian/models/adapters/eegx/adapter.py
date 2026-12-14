"""EEG-X adapter (Mohammadi Foumani et al. 2026, arXiv:2511.08861).

Device-agnostic, noise-robust EEG foundation model from Emotiv. OBrian
exposes the released four-layer TUAB (TUH Abnormal) encoder for transfer
learning — a headless checkpoint; embeddings are the mean of contextualized
spectral-spatial tokens.

Code vendored from braindecode PR #1892 ``braindecode/models/eegx.py``
(BSD-3-Clause — see vendor/NOTICE); upstream weights
``TUAB_Axon.pth`` from github.com/Emotiv/EEG-X @ be72d069 (research and
academic use only, per Emotiv's terms — declared in the manifest).

Input contract (braindecode EEGX docs + converter):
  * ``(B, C, T)`` EEG at **128 Hz**; unnormalized one-sided FFT magnitudes of
    rectangular patches (patch_size=128, stride=32) — no amplitude
    normalization upstream, so OBrian applies only volts->uV scaling.
  * ``chs_info`` maps channel names onto the configured montage
    (Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fz Cz Pz); subsets and
    permutations are supported, each name must resolve to a distinct site.
  * Windows of ``n_times=1280`` samples (10 s @128 Hz).

Checkpoint conversion replicates ``convert_eegx.py``: SHA-256 verification,
``contex_encoder.TRMs.*`` -> ``encoder.*`` key remapping, qkv weight concat,
and the computed ``tokenizer.spatial_encoding`` buffer.
"""

from __future__ import annotations

import hashlib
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

_SFREQ = 128.0
_WIN = 1280  # n_times from the converter (10 s at 128 Hz)
_PATCH = 128
_STRIDE = 32
_EMBED_DIM = 16
_MONTAGE = (
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T7",
    "T8",
    "P7",
    "P8",
    "Fz",
    "Cz",
    "Pz",
)
_WEIGHT_NAME = "TUAB_Axon.pth"
_SHA256 = "48b3bd9821267fbb607f59c53d069f2c2075be72eebd6fe7dbb43f7c6994abf2"
_WEIGHT_URL = (
    "https://github.com/Emotiv/EEG-X/raw/"
    "be72d06914aeeba846ac2b47e0ab102b25acd89c/Checkpoints/TUAB/TUAB_Axon.pth"
)


class EegxAdapter(BaseModelAdapter):
    # Checkpoint + montage are class attributes so task variants (STEW,
    # DREAMER, TUEV) can subclass with their own Emotiv weights.
    _weight_name = _WEIGHT_NAME
    _sha256 = _SHA256
    _weight_url = _WEIGHT_URL
    _montage = "tuh"
    _montage_names = _MONTAGE

    def __init__(self, model_dir: Path | str | None = None) -> None:
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._state = None
        self._n_times = _WIN
        self._eegx_cls = None
        self._channel_models: dict[tuple[str, ...], Any] = {}
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.eegx.eegx import EEGX
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'eeg-x' model requires torch, numpy, mne and braindecode. "
                f"{install_hint('braindecode')}"
            ) from e

        ckpt = self._checkpoint_path()
        with ckpt.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != self._sha256:
            raise ValidationError(
                f"EEG-X checkpoint SHA-256 mismatch for {ckpt.name}: "
                f"{digest} (expected {self._sha256})."
            )
        original = torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"]

        pe = original["PositionalEncoding.pe"][0]
        # Probe instance to learn n_layers for the key remap, then keep the
        # converted state; per-channel-set models are built lazily in encode().
        probe = EEGX(n_outputs=None, n_times=int(pe.size(0)), sfreq=_SFREQ, montage=self._montage)
        state = _convert_state(original, len(probe.encoder))
        # Emotiv built this table from its CSV rather than storing it in the archive.
        state["tokenizer.spatial_encoding"] = probe.tokenizer.spatial_encoding
        probe.load_state_dict(state, strict=True)
        self._state = {k: v for k, v in probe.state_dict().items()}
        self._n_times = int(pe.size(0))
        self._eegx_cls = EEGX
        self._channel_models = {}
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._state = None
        self._eegx_cls = None
        self._channel_models = {}
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "eeg":
            raise ValidationError(f"'eeg-x' supports eeg only, got '{modality}'.")
        arr, names, _ = self._eeg(data, {})
        if arr.shape[1] == 0:
            raise ValidationError("Recording has no time points.")
        resolvable = self._resolvable(names)
        if not resolvable:
            raise ValidationError(
                f"No channels resolve to the {self._montage} montage sites "
                f"({', '.join(self._montage_names)}). Got: {names[:8]}."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        self._require_loaded()
        torch = self._torch

        arr, names, sfreq = self._eeg(data, kwargs)
        win = self._n_times

        applied_resample = abs(sfreq - _SFREQ) > 0.5
        if applied_resample:
            arr = sh.resample(arr, sfreq, _SFREQ)
        n_times = arr.shape[1]
        n_win = n_times // win
        kept = n_times - n_win * win
        if n_win == 0:
            raise ValidationError(
                f"Recording too short: need >= {win} samples at {_SFREQ:g} Hz "
                f"(after resampling), got {n_times}."
            )

        # Restrict to channels that resolve to distinct montage sites.
        keep = self._select_channels(names)
        arr = arr[keep]
        names = [names[i] for i in keep]
        if arr.shape[0] == 0:
            raise ValidationError(f"No channels resolve to the {self._montage} montage.")
        model = self._model_for(tuple(names))

        preprocessing = PreprocessingRecord(
            resampling=Resampling(
                from_hz=sfreq,
                to_hz=_SFREQ,
                method="scipy.signal.resample" if applied_resample else None,
                applied=applied_resample,
            ),
            scaling=Scaling(method="custom", scope="global"),
            normalization="volts->uV; unnormalized FFT magnitudes (upstream)",
            channels=ChannelSelection(
                names=names,
                count=arr.shape[0],
                mode="explicit" if kwargs.get("channels") else "all",
            ),
            windowing=Windowing(
                window_samples=win,
                input_samples=n_times,
                n_windows=n_win,
                discarded_samples=kept,
                incomplete="drop",
            ),
            notes=[
                "128 Hz is the upstream rate; windows of 1280 samples (10 s)",
                f"channels mapped onto the {self._montage} montage via chs_info",
                "embedding is the mean of contextualized spectral tokens",
                "TUAB encoder is headless (no classifier) — transfer-learning weights",
            ],
        ).to_dict()

        arr = (arr * 1e6).astype(np.float32)  # volts -> uV
        embeddings = []
        with torch.inference_mode():
            for i in range(n_win):
                sig = arr[:, i * win : (i + 1) * win]
                x = torch.tensor(sig[None], dtype=torch.float32, device=self._device)
                out = model(x, return_features=True)
                embeddings.append(out["embedding"][0].float().cpu())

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
            "checkpoint": self._weight_name,
            "embedding_dim": _EMBED_DIM,
            "window_samples": _WIN,
            "sampling_rate": _SFREQ,
            "montage": self._montage,
            "upstream": "Emotiv/EEG-X",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_loaded(self) -> None:
        if self._state is None or self._eegx_cls is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")

    def _model_for(self, names: tuple[str, ...]):
        """Build (once per channel set) an EEGX with chs_info for these names."""
        if names in self._channel_models:
            return self._channel_models[names]
        chs_info = [{"ch_name": n} for n in names]
        model = self._eegx_cls(
            n_outputs=None,
            n_times=self._n_times,
            sfreq=_SFREQ,
            montage=self._montage,
            chs_info=chs_info,
        )
        model.load_state_dict(self._state, strict=True)
        model.to(self._device).eval()
        self._channel_models[names] = model
        return model

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            hits = [
                p
                for p in sorted(self._model_dir.rglob("*"))
                if p.name == self._weight_name or p.suffix == ".pth"
            ]
            if hits:
                return hits[0]
        raise ModelDependencyError(
            f"EEG-X weights '{self._weight_name}' not found in model_dir. "
            f"Expected the Emotiv TUAB_Axon.pth artifact (see manifest)."
        )

    @staticmethod
    def _eeg(data: BrainRecording, kwargs: dict[str, Any]) -> tuple[np.ndarray, list[str], float]:
        """Return (C, T) float32 array, channel names, sfreq."""
        if data.source_path is not None or isinstance(data.data, (str, Path)):
            path = data.source_path or Path(data.data)
            if path.suffix in (".npy", ".npz"):
                arr = EegxAdapter._as_array(data)
                names = list(data.channel_names)
                if names and len(names) != arr.shape[0]:
                    raise ValidationError(
                        f"channel_names has {len(names)} entries but data has "
                        f"{arr.shape[0]} channels."
                    )
                return arr, names, sh.require_sfreq(data.sampling_rate, "eeg-x")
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
        return arr, names, sh.require_sfreq(data.sampling_rate, "eeg-x")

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

    def _resolve_one(self, name: str) -> int | None:
        """Montage position for one channel name, or None if unresolvable."""
        try:
            from braindecode.models.util import resolve_channel_indices
            from braindecode.modules.channels import _ALIASES
        except ImportError:
            return None
        ch = _ALIASES.get(name.lower(), name)
        try:
            idx = resolve_channel_indices([{"ch_name": ch}], list(self._montage_names))
        except Exception:
            return None
        return int(idx[0]) if idx else None

    def _resolvable(self, names: list[str]) -> bool:
        return any(self._resolve_one(n) is not None for n in names)

    def _select_channels(self, names: list[str]) -> list[int]:
        """Row indices of channels resolving to distinct montage sites."""
        keep: list[int] = []
        used: set[int] = set()
        for i, n in enumerate(names):
            idx = self._resolve_one(n)
            if idx is not None and idx not in used:
                used.add(idx)
                keep.append(i)
        return keep


# -- checkpoint conversion (port of braindecode convert_eegx.py) ---------------


def _parameter_names(n_layers: int, classifier: bool):
    """Map each Braindecode parameter to its ordered tuple of source tensors."""
    modules = {
        "tokenizer.projection": "InputEmbedding.patch_embedding.projection",
        "tokenizer.patch_norm": "Norm",
        "tokenizer.position_norm": "Norm2",
    }
    if classifier:
        modules["final_layer"] = "predict_head"
    for i in range(n_layers):
        src, dst = f"contex_encoder.TRMs.{i}.", f"encoder.{i}."
        for suffix in ("weight", "bias"):
            yield (
                dst + "qkv." + suffix,
                tuple(src + f"attn.linear_layers.{j}.{suffix}" for j in range(3)),
            )
        modules.update(
            {
                dst + "projection": src + "attn.output_linear",
                dst + "ffn.0": src + "ffn.linear1",
                dst + "ffn.3": src + "ffn.linear2",
                dst + "attn_norm": src + "skipconnect1.norm",
                dst + "ffn_norm": src + "skipconnect2.norm",
            }
        )
        yield dst + "attn_scale", (src + "skipconnect1.a",)
        yield dst + "ffn_scale", (src + "skipconnect2.a",)
    for dst, src in modules.items():
        for suffix in (".weight", ".bias"):
            yield dst + suffix, (src + suffix,)


def _convert_state(original: dict[str, Any], n_layers: int) -> dict[str, Any]:
    import torch

    state = {}
    for dst, names in _parameter_names(n_layers, classifier=False):
        values = [original[n] for n in names]
        state[dst] = values[0] if len(values) == 1 else torch.cat(values)
    return state
