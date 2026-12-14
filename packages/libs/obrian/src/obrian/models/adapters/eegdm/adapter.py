"""EEGDM adapter (jhpuah/EEGDM 2025; weights MIT per HF, code license unstated).

EEGDM is a class-conditional diffusion model over single EEG channels: a
20-layer Wavenet of S4 (state-space) convolutions (d_model 128), conditioned
on the channel identity of the 22 derivation bipolar TCP montage and trained
to denoise 1000-sample (5 s @ 200 Hz) single-channel segments. Embeddings are
extracted upstream (``src/caching.py``) by running the frozen EMA backbone at
a fixed small diffusion timestep (t=1) and reading the internal gate
activations of every layer; each input channel is paired with its matching
channel-identity conditional. The ``LatentActivityReducer`` then pools the
std of gate activations over 200-sample non-overlapping windows, producing
the structured tensor consumed by all downstream tasks:
``(layers=20, pools, channels=22, hidden=128)`` per window.

Input contract (upstream ``src/preprocessing.py`` + ``conf/cache/base.yaml``):
  - continuous EEG convertible to the 22-derivation bipolar TCP montage —
    the same derivation arithmetic as upstream's ``mne.set_bipolar_reference``
    call (FP1-F7, F7-T3, ..., P4-O2); requires the underlying 10-20 electrodes
    including A1/A2; legacy T3/T4/T5/T6 names accepted;
  - bandpass 0.1-75 Hz + 50 Hz notch + resample to 200 Hz (upstream filter
    chain), amplitude scale volts x 1e4 (i.e. microvolts / 100), then staged
    mu-law companding (mu=255 outside +/-1);
  - cut into non-overlapping 1000-sample windows (5 s), incomplete tail
    dropped.

Output: no single flat canonical embedding exists upstream — downstream tasks
train transformer towers on the full structured tensor. The adapter exposes:
  - ``embeddings``: compact per-channel embedding (22, 128), the reduced
    activations mean-pooled over layers, time-pools and windows;
  - ``per_layer``: (20, 22, 128) reduced activations mean-pooled over
    time-pools and windows — the layer-resolved representation downstream
    towers consume;
  - ``windows``: the full reduced tensor per window, (n_windows, 20, 5, 22, 128).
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
from obrian.models.base import BaseModelAdapter

from .. import _shared as sh

_RATE = 200  # upstream sfreq
_WINDOW = 1000  # 5 s upstream segment length
_N_CLASS = 22  # channel-identity conditionals = bipolar TCP derivations

# upstream bipolar_ch_order (TCP montage), as (anode, cathode) in 10-20 names
_TCP_PAIRS = [
    ("FP1", "F7"),
    ("F7", "T3"),
    ("T3", "T5"),
    ("T5", "O1"),
    ("FP2", "F8"),
    ("F8", "T4"),
    ("T4", "T6"),
    ("T6", "O2"),
    ("A1", "T3"),
    ("T3", "C3"),
    ("C3", "CZ"),
    ("C4", "CZ"),
    ("T4", "C4"),
    ("A2", "T4"),
    ("FP1", "F3"),
    ("F3", "C3"),
    ("C3", "P3"),
    ("P3", "O1"),
    ("FP2", "F4"),
    ("F4", "C4"),
    ("C4", "P4"),
    ("P4", "O2"),
]
TCP_NAMES = [f"{a}-{c}" for a, c in _TCP_PAIRS]
_ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}  # modern -> legacy


def _staged_mu_law(x: np.ndarray, mu: float = 255.0, scale: float = 1.0) -> np.ndarray:
    """Upstream src/util.py staged_mu_law, verbatim semantics."""
    x = scale * x
    mu_x = np.sign(x) * np.log(1 + mu * np.abs(x)) / np.log(1 + mu)
    out = x.copy()
    out[x > 1] = mu_x[x > 1]
    out[x < -1] = mu_x[x < -1]
    return out / scale


class _StubModule:
    """Pickle stub for the training repo's ``src.*`` modules embedded in the ckpt."""

    @staticmethod
    def install() -> None:
        import sys
        import types

        class _Stub(types.ModuleType):
            def __getattr__(self, name):
                cls = type(name, (), {})
                setattr(self, name, cls)
                return cls

        for mod in ("src", "src.util"):
            if mod not in sys.modules or not hasattr(sys.modules[mod], "__file__"):
                sys.modules.setdefault(mod, _Stub(mod))


class EegdmAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._torch = None
        self._device = "cpu"
        self._extractor = None
        self._reducer = None

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.eegdm.classifier import (
                LatentActivityExtractor,
                LatentActivityReducer,
            )
            from obrian.vendor.eegdm.diffusion_model import Wavenet
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, einops, numpy and scipy. "
                f"{install_hint('eegdm')}"
            ) from e
        from obrian.core.device import detect_device

        self._device = detect_device(device).resolved
        _StubModule.install()
        ckpt = torch.load(str(self._checkpoint_path()), map_location="cpu", weights_only=False)
        sd = {
            k[len("ema.ema_model.") :]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("ema.ema_model.")
        }
        if not sd:
            raise ValidationError(
                f"EEGDM checkpoint at {self._checkpoint_path()} has no ema.ema_model weights."
            )
        hp = ckpt.get("hyper_parameters", {})
        kw = dict(hp.get("model_kwargs") or {})
        if kw.get("n_class") != _N_CLASS or kw.get("n_layer") != 20:
            raise ValidationError(
                f"EEGDM checkpoint hyperparameters differ from the expected backbone: {kw}"
            )
        model = Wavenet(**kw)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise ValidationError(
                f"EEGDM checkpoint mismatch: missing={missing[:4]} unexpected={unexpected[:4]}"
            )
        del ckpt, sd
        model.to(self._device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self._extractor = LatentActivityExtractor(
            model=model, diffusion_t=1, query=["gate"], use_cond=None
        ).to(self._device)
        self._reducer = LatentActivityReducer(
            query=["gate"],
            reduce=["std"],
            rescale=False,
            L=_WINDOW,
            window_size=200,
            window_step=200,
            pool_merge="share",
            multi_query_merge="seq",
        ).to(self._device)
        self._torch = torch

    def unload(self) -> None:
        self._extractor = None
        self._reducer = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "eeg":
            raise ValidationError(f"'{self.manifest.id}' supports eeg only, got '{modality}'.")

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        torch = self._require_torch()
        arr, names, sfreq = sh.extract_eeg(data, kwargs, None, model_id=self.manifest.id)
        sfreq = sh.require_sfreq(sfreq, self.manifest.id)
        arr = np.asarray(arr, dtype=np.float64)  # (channels, samples), volts from MNE

        tcp, src_names = self._to_tcp(arr, names)

        resampled = False
        if abs(sfreq - _RATE) > 1e-9:
            tcp = sh.resample(tcp.astype(np.float32), sfreq, float(_RATE)).astype(np.float64)
            resampled = True

        # upstream filter chain: bandpass 0.1-75 Hz + 50 Hz notch (config value)
        tcp = self._filter(tcp, _RATE)

        # upstream scale: volts x 1e4 (microvolts / 100); mu-law companding.
        # MNE input arrives in volts; numpy input is conventionally microvolts —
        # normalise to the same scale either way.
        scale_note = "x1e4 (upstream volt scale)"
        if float(np.abs(tcp).max()) > 1e-2:  # clearly already microvolts or larger
            tcp = tcp / 100.0
            scale_note = "uV/100 (equivalent to upstream volts x 1e4)"
        else:
            tcp = tcp * 1e4
        tcp = _staged_mu_law(tcp)

        # non-overlapping 1000-sample windows, drop incomplete tail
        n_samples = tcp.shape[1]
        n_win = n_samples // _WINDOW
        if n_win < 1:
            raise ValidationError(
                f"EEGDM needs at least {_WINDOW} samples (5 s @ 200 Hz) after "
                f"resampling, got {n_samples}."
            )
        tcp = tcp[:, : n_win * _WINDOW]
        windows = np.ascontiguousarray(
            tcp.reshape(len(TCP_NAMES), n_win, _WINDOW).transpose(1, 0, 2)
        )  # (n_win, 22, 1000)

        preprocessing = PreprocessingRecord(
            resampling=Resampling(
                from_hz=float(sfreq),
                to_hz=float(_RATE),
                method="scipy.signal.resample" if resampled else None,
                applied=resampled,
            ),
            scaling=Scaling(method="volt_x1e4_staged_mu_law", scope="global", params={"mu": 255}),
            normalization=(
                "bandpass 0.1-75 Hz + 50 Hz notch (upstream filter chain), amplitude "
                "scaled to volts x 1e4 then staged mu-law companding outside +/-1"
            ),
            channels=ChannelSelection(names=list(TCP_NAMES), count=_N_CLASS, mode="explicit"),
            windowing=Windowing(
                window_samples=_WINDOW,
                input_samples=n_samples,
                n_windows=n_win,
                discarded_samples=n_samples - n_win * _WINDOW,
                incomplete="drop",
                duration_s=_WINDOW / _RATE,
            ),
            geometry=(
                "re-referenced to the 22-derivation bipolar TCP montage by direct "
                "pairwise subtraction (upstream mne.set_bipolar_reference arithmetic); "
                f"source channels: {src_names}"
            ),
            notes=[
                f"amplitude scale: {scale_note}",
                "embedding = gate-activation std pooled per 200-sample window at diffusion t=1 "
                "(upstream cache config base.yaml)",
                "no canonical flat embedding exists upstream; see adapter docstring",
            ],
        ).to_dict()

        x = torch.from_numpy(windows.astype(np.float32)).to(self._device)
        latents, reduced = [], []
        with torch.no_grad():
            for i in range(x.shape[0]):
                la = self._extractor((x[i : i + 1],))
                latents.append(la)
                reduced.append(self._reducer(la))
        latents = torch.cat(latents, dim=0)  # (n_win, 22, 20, 1, 1000, 128)
        reduced = torch.cat(reduced, dim=0)  # (n_win, 20, 1, 5, 1, 22, 128)

        # reduced dims: (n_win, layers=20, T=1, pools=5, Q=1, channels=22, hidden=128)
        r = reduced[:, :, 0, :, 0]  # (n_win, 20, 5, 22, 128)
        per_layer = r.mean(dim=(0, 2)).float()  # (20, 22, 128) — mean over windows+pools
        per_channel = per_layer.mean(dim=0).float()  # (22, 128) — mean over layers
        full = r.permute(0, 1, 2, 3, 4).float()  # keep structured per-window tensor
        return {
            "embeddings": per_channel,
            "per_layer": per_layer,
            "windows": full,
            "shape": list(per_channel.shape),
            "dtype": str(per_channel.dtype),
            "device": self._device,
            "preprocessing": preprocessing,
        }

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "montage": "22-derivation bipolar TCP (auto-referenced)",
            "rate_hz": _RATE,
            "window_samples": _WINDOW,
            "upstream": "jhpuah/EEGDM",
        }

    # -- helpers ----------------------------------------------------------------

    @staticmethod
    def _to_tcp(arr: np.ndarray, names: list[str]):
        """Re-reference to the 22 bipolar TCP derivations by pairwise subtraction."""
        upper = {}
        for i, n in enumerate(names):
            key = n.upper().replace("EEG ", "").replace("-REF", "").replace("-LE", "").strip()
            key = _ALIASES.get(key, key)
            upper.setdefault(key, i)
        missing = sorted({p for pair in _TCP_PAIRS for p in pair} - set(upper))
        if missing:
            raise ValidationError(
                f"EEGDM requires the 10-20 electrodes for the bipolar TCP montage; "
                f"missing: {missing}. Got channels: {names}."
            )
        tcp = np.stack([arr[upper[a]] - arr[upper[c]] for a, c in _TCP_PAIRS], axis=0)
        return tcp, list(names)

    @staticmethod
    def _filter(x: np.ndarray, sfreq: float) -> np.ndarray:
        """Upstream filter chain: 0.1-75 Hz bandpass + 50 Hz notch (zero-phase)."""
        from scipy import signal as sp

        nyq = sfreq / 2.0
        b, a = sp.butter(4, [0.1 / nyq, 75.0 / nyq], btype="band")
        x = sp.filtfilt(b, a, x, axis=1)
        bn, an = sp.iirnotch(50.0 / nyq, Q=30)
        return sp.filtfilt(bn, an, x, axis=1)

    def _require_torch(self):
        if self._torch is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._torch

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob("backbone.ckpt"))
            if hits:
                return hits[0]
        raise NotLoadedError(
            f"EEGDM checkpoint not found under {self._model_dir}. "
            f"Run `obrian pull {self.manifest.id}` first."
        )
