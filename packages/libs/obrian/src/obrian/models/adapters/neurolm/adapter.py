"""NeuroLM neural-tokenizer adapters (Jiang et al., ICLR 2025; MIT code /
CC-BY-4.0 weights).

Code: https://github.com/935963004/NeuroLM. The EEG neural tokenizer
(``NeuralTransformer`` + GPT ``Block`` primitives) is vendored under
``obrian/vendor/neurolm/`` — import lines rewritten to relative; the LLM,
VQ trainer and dataset code are not vendored. Weights: HF
``Weibang/NeuroLM`` ``checkpoints/NeuroLM-{B,L,XL}.pt`` — each checkpoint
carries its own ``tokenizer.*`` weights, exposed as separate model IDs:

  - ``neurolm-b``:  GPT2-B backbone (n_embd 768), tokenizer n_layer=12,
    n_head=12, n_embd=768 — ~0.4B total params (checkpoint 2.4 GB).
  - ``neurolm-l`` / ``neurolm-xl``: larger GPT2 backbones; the tokenizer
    architecture is identical (n_embd=768 output), only GPT size differs —
    the adapter loads ``tokenizer.*`` weights from each checkpoint.

Input contract (upstream ``dataset.py`` + README preprocessing):
  - EEG in microvolts, resampled to 200 Hz, 0.1-75 Hz band-pass, 50/60 Hz
    notch — the adapter applies all of these and records them.
  - Channel names are mapped onto upstream's ``standard_1020`` electrode
    list (~150 positions); unknown names map to the 'pad' embedding.
  - The signal is cut into 1-s (200-sample) segments per channel; each
    (channel, second) pair is one token row — the tokenizer consumes
    rows of 200 samples, up to block_size=1024 rows per forward.

Output: per-token EEG embeddings ``(total_rows, 768)`` plus a mean-pooled
``(1, 768)`` embedding. Padded rows are excluded.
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

_HF_REPO = "Weibang/NeuroLM"
_SFREQ = 200.0
_SEG = 200  # 1 s at 200 Hz
_BLOCK = 1024  # tokenizer block_size (rows per forward)

# upstream standard_1020 electrode list (dataset.py), incl. 'pad'
standard_1020 = [
    "FP1",
    "FPZ",
    "FP2",
    "AF9",
    "AF7",
    "AF5",
    "AF3",
    "AF1",
    "AFZ",
    "AF2",
    "AF4",
    "AF6",
    "AF8",
    "AF10",
    "F9",
    "F7",
    "F5",
    "F3",
    "F1",
    "FZ",
    "F2",
    "F4",
    "F6",
    "F8",
    "F10",
    "FT9",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "FCZ",
    "FC2",
    "FC4",
    "FC6",
    "FT8",
    "FT10",
    "T9",
    "T7",
    "C5",
    "C3",
    "C1",
    "CZ",
    "C2",
    "C4",
    "C6",
    "T8",
    "T10",
    "TP9",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "CPZ",
    "CP2",
    "CP4",
    "CP6",
    "TP8",
    "TP10",
    "P9",
    "P7",
    "P5",
    "P3",
    "P1",
    "PZ",
    "P2",
    "P4",
    "P6",
    "P8",
    "P10",
    "PO9",
    "PO7",
    "PO5",
    "PO3",
    "PO1",
    "POZ",
    "PO2",
    "PO4",
    "PO6",
    "PO8",
    "PO10",
    "O1",
    "OZ",
    "O2",
    "O9",
    "CB1",
    "CB2",
    "IZ",
    "O10",
    "T3",
    "T5",
    "T4",
    "T6",
    "M1",
    "M2",
    "A1",
    "A2",
    "CFC1",
    "CFC2",
    "CFC3",
    "CFC4",
    "CFC5",
    "CFC6",
    "CFC7",
    "CFC8",
    "CCP1",
    "CCP2",
    "CCP3",
    "CCP4",
    "CCP5",
    "CCP6",
    "CCP7",
    "CCP8",
    "T1",
    "T2",
    "FTT9h",
    "TTP7h",
    "TPP9h",
    "FTT10h",
    "TPP8h",
    "TPP10h",
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
    "pad",
    "I1",
    "I2",
]

_STANDARD_1020 = standard_1020
_PAD_IDX = standard_1020.index("pad")


class _NeuroLMAdapter(BaseModelAdapter):
    """Shared tokenizer adapter; subclasses fix checkpoint + variant."""

    VARIANT = ""
    CHECKPOINT = ""

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._tokenizer = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.neurolm.model_neural_transformer import (
                NeuralTransformer,
                NTConfig,
            )
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, einops, "
                f"mne, numpy and scipy. {install_hint(self.manifest.id)}"
            ) from e

        # else-branch config from upstream model_neurolm.py (tokenizer
        # trained jointly with the LLM, n_embd == GPT n_embd == 768)
        conf = NTConfig(
            n_layer=12,
            n_head=12,
            n_embd=768,
            block_size=_BLOCK,
            bias=False,
            dropout=0.0,
            num_classes=0,
            in_chans=1,
            out_chans=16,
            use_mean_pooling=True,
        )
        tok = NeuralTransformer(conf)
        ckpt_path = self._resolve_checkpoint()
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state = ckpt["model"] if "model" in ckpt else ckpt
        # DDP-saved checkpoints (NeuroLM-L/XL) prefix every key with
        # '_orig_mod.' — strip it before matching 'tokenizer.*' submodule
        # weights, same as upstream model_neurolm.py.
        state = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in state.items()}
        tok_state = {
            k.removeprefix("tokenizer."): v for k, v in state.items() if k.startswith("tokenizer.")
        }
        if not tok_state:
            raise ModelDependencyError(f"'{self.CHECKPOINT}' contains no 'tokenizer.*' weights.")
        missing, unexpected = tok.load_state_dict(tok_state, strict=False)
        if unexpected:
            raise ModelDependencyError(
                f"'{self.CHECKPOINT}' has unexpected tokenizer keys: {unexpected[:5]}"
            )
        tok.to(device).eval()
        self._tokenizer = tok
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._tokenizer = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "eeg":
            raise ValidationError(f"'{self.manifest.id}' supports eeg only, got '{modality}'.")
        arr, names, sfreq = self._eeg(data)
        self._chan_idx(names, arr.shape[0])
        n_at_200 = int(round(arr.shape[1] * _SFREQ / sfreq))
        if n_at_200 < _SEG:
            raise ValidationError(
                f"'{self.manifest.id}' needs at least 1 s of EEG at {_SFREQ:.0f} Hz; "
                f"got {arr.shape[1] / sfreq:.1f} s."
            )

    # -- inference ----------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        tok = self._require_model()
        torch = self._torch
        arr, names, sfreq = self._eeg(data)

        applied_resample = sfreq != _SFREQ
        if applied_resample:
            arr = sh.resample(arr, sfreq, _SFREQ)
        arr = sh.bandpass(arr, _SFREQ, 0.1, 75.0)
        arr = sh.notches(arr, _SFREQ, [50.0, 60.0])
        # upstream pickles are /100 -> microvolts; MNE gives Volts
        to_uv = 1e6 if float(np.abs(arr).max()) < 0.1 else 1.0
        arr = (arr * to_uv / 100.0).astype(np.float32)

        chan_idx = self._chan_idx(names, arr.shape[0])
        total = arr.shape[1]
        n_seg = total // _SEG
        arr = arr[:, : n_seg * _SEG]

        # rows: for each 1-s segment a, all channels -> (A*N, 200)
        segs = arr.reshape(arr.shape[0], n_seg, _SEG)
        x_rows = segs.transpose(1, 0, 2).reshape(-1, _SEG)  # (A*N, 200)
        n_ch = arr.shape[0]
        seg_per_block = _BLOCK // n_ch
        all_tokens, all_counts = [], []

        for start in range(0, n_seg, seg_per_block):
            a_end = min(start + seg_per_block, n_seg)
            rows = x_rows[start * n_ch : a_end * n_ch]
            pad = _BLOCK - rows.shape[0]
            if pad > 0:
                rows = np.concatenate([rows, np.zeros((pad, _SEG), dtype=np.float32)])
            input_chans = [chan_idx[ch] for _a in range(a_end - start) for ch in range(n_ch)] + [
                _PAD_IDX
            ] * pad
            input_times = [a for a in range(start, a_end) for _ in range(n_ch)] + [0] * pad
            input_mask = [1] * (a_end - start) * n_ch + [0] * pad

            x = torch.from_numpy(rows[None]).to(self._device)
            ic = torch.tensor([input_chans], device=self._device)
            it = torch.tensor([input_times], device=self._device)
            im = torch.tensor([input_mask], device=self._device, dtype=torch.bool)
            mask = im.unsqueeze(1).repeat(1, _BLOCK, 1).unsqueeze(1)
            with torch.no_grad():
                out = tok(x, ic, it, mask, return_all_tokens=True)  # (1, 1024, 768)
            real = out[0, : (a_end - start) * n_ch]
            all_tokens.append(real.cpu().numpy())
            all_counts.append(real.shape[0])

        tokens = np.concatenate(all_tokens, axis=0)  # (rows, 768)
        emb = tokens.mean(axis=0, keepdims=True)  # (1, 768)
        return {
            "embeddings": emb,
            "tokens": tokens,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": str(self._device),
            "preprocessing": PreprocessingRecord(
                resampling=Resampling(
                    from_hz=sfreq,
                    to_hz=_SFREQ,
                    method="scipy.signal.resample" if applied_resample else None,
                    applied=applied_resample,
                ),
                scaling=Scaling(method="uv_div100", scope="global", params={"scale": 0.01}),
                normalization="0.1-75 Hz band-pass + 50/60 Hz notch, uV/100 (upstream)",
                filters=[
                    {"type": "bandpass", "low": 0.1, "high": 75.0, "order": 4},
                    {"type": "notch", "freqs": [50.0, 60.0]},
                ],
                channels=ChannelSelection(names=names, count=n_ch, mode="all"),
                windowing=Windowing(
                    window_samples=_SEG,
                    input_samples=total,
                    n_windows=n_seg * n_ch,
                    discarded_samples=total - n_seg * _SEG,
                    incomplete="drop",
                    duration_s=float(n_seg),
                ),
                notes=[
                    f"variant={self.VARIANT}: tokenizer rows = channels x 1-s segments",
                    f"token_rows={tokens.shape[0]}, block_size={_BLOCK}",
                    "channel names mapped to upstream standard_1020 indices; "
                    "unknown names use the 'pad' embedding",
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
            "checkpoint": self.CHECKPOINT,
            "sfreq": _SFREQ,
            "segment_samples": _SEG,
            "block_rows": _BLOCK,
            "d_model": 768,
            "upstream": _HF_REPO,
        }

    # -- helpers --------------------------------------------------------------

    def _require_model(self):
        if self._tokenizer is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._tokenizer

    def _resolve_checkpoint(self) -> Path:
        if self._model_dir is not None:
            hits = [
                h
                for h in sorted(self._model_dir.rglob("*.pt"))
                if self.VARIANT.upper() in h.name.upper()
            ]
            if hits:
                return hits[0]
            hits = sorted(self._model_dir.rglob("*.pt"))
            if len(hits) == 1:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading '{self.CHECKPOINT}' requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(_HF_REPO, self.CHECKPOINT))

    def _eeg(self, data: BrainRecording) -> tuple[np.ndarray, list[str], float]:
        """Return (C, T) float32 array in Volts, channel names, sfreq."""
        if data.source_path is not None or isinstance(data.data, (str, Path)):
            path = data.source_path or Path(data.data)
            if path.suffix in (".npy", ".npz"):
                arr = self._as_array(data)
                names = list(data.channel_names)
                sfreq = sh.require_sfreq(data.sampling_rate, self.manifest.id)
                return arr, names, sfreq
            raw = sh.read_raw(path, preload=True)
            raw.pick(sh.channel_picks(raw, "eeg"))
            arr = raw.get_data().astype(np.float32)
            return arr, list(raw.ch_names), float(raw.info["sfreq"])
        arr = np.asarray(data.data, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValidationError(f"Expected (channels, samples) EEG, got {arr.shape}.")
        names = list(data.channel_names)
        sfreq = sh.require_sfreq(data.sampling_rate, self.manifest.id)
        if names and len(names) != arr.shape[0]:
            raise ValidationError(
                f"channel_names has {len(names)} entries but data has {arr.shape[0]} channels."
            )
        return arr, names, sfreq

    @staticmethod
    def _as_array(data: BrainRecording) -> np.ndarray:
        d = data.data
        if data.source_path is not None or isinstance(d, (str, Path)):
            path = data.source_path or Path(d)
            if path.suffix == ".npz":
                z = np.load(path)
                d = z[z.files[0]]
            else:
                d = np.load(path)
        arr = np.asarray(d, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        return arr

    @staticmethod
    def _chan_idx(names: list[str], n_ch: int) -> list[int]:
        """Map channel names onto upstream standard_1020 indices."""
        lookup = {n.strip().upper(): i for i, n in enumerate(_STANDARD_1020)}
        idx = []
        for n in names:
            key = n.strip().upper()
            idx.append(lookup.get(key, _PAD_IDX))
        if len(idx) != n_ch:
            raise ValidationError(
                f"channel_names has {len(idx)} entries but data has {n_ch} channels."
            )
        return idx


class NeuroLmBAdapter(_NeuroLMAdapter):
    """NeuroLM-B: GPT2-B (n_embd 768) + neural tokenizer, ~0.4B params."""

    VARIANT = "b"
    CHECKPOINT = "checkpoints/NeuroLM-B.pt"


class NeuroLmLAdapter(_NeuroLMAdapter):
    """NeuroLM-L: larger GPT2 backbone; same 768-d tokenizer."""

    VARIANT = "l"
    CHECKPOINT = "checkpoints/NeuroLM-L.pt"


class NeuroLmXLAdapter(_NeuroLMAdapter):
    """NeuroLM-XL: 1.7B-param GPT2 backbone; same 768-d tokenizer."""

    VARIANT = "xl"
    CHECKPOINT = "checkpoints/NeuroLM-XL.pt"
