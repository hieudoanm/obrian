# signal-jepa — runnable OBrian example (converted from the retired
# examples/models/single/signal-jepa.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/braindecode/signal-jepa.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import mne
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "eeg_62ch_signaljepa_120s_250hz_raw.fif"

if not path.exists():
    sfreq, n = 250, 250 * 120
    t = np.arange(n) / sfreq
    rng = np.random.default_rng(42)
    ch_names = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6', 'T7', 'C3', 'Cz', 'C4', 'T8', 'TP9', 'CP5', 'CP1', 'CP2', 'CP6', 'TP10', 'P7', 'P3', 'Pz', 'P4', 'P8', 'PO9', 'O1', 'Oz', 'O2', 'PO10', 'FC3', 'FC4', 'C5', 'C1', 'C2', 'C6', 'CP3', 'CPz', 'CP4', 'P1', 'P2', 'POz', 'FT9', 'FTT9h', 'TTP7h', 'TP7', 'TPP9h', 'FT10', 'FTT10h', 'TPP8h', 'TP8', 'TPP10h', 'F9', 'F10', 'AF7', 'AF3', 'AF4', 'AF8', 'PO3', 'PO4']
    data = np.zeros((len(ch_names), n), dtype=np.float32)
    for i in range(len(ch_names)):
        pink = np.convolve(rng.standard_normal(n), np.ones(50) / 50, mode="same")
        data[i] = (pink * 3e-5
                   + 20e-6 * np.sin(2 * np.pi * 10 * t + i)
                   + 10e-6 * np.sin(2 * np.pi * 20 * t))
    info = mne.create_info(ch_names, sfreq, "eeg")
    raw = mne.io.RawArray(data, info)
    raw.save(path, overwrite=True, verbose="ERROR")
    print("created", path)
else:
    print("reusing", path)


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("signal-jepa", device=DEVICE)

recording = load_recording(str(path), modality="eeg")
result = handle.encode(recording)


out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("duration:  ", result["metadata"]["duration_seconds"], "s")
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
