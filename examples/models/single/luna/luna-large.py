# luna-large — runnable OBrian example (converted from the retired
# examples/models/single/luna-large.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/luna/luna-large.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import mne
from pathlib import Path
from obrian.data.formats import load_recording

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "eeg_34ch_120s_250hz_raw.fif"

if not path.exists():
    sfreq, n = 250, 250 * 120
    t = np.arange(n) / sfreq
    rng = np.random.default_rng(42)
    ch_names = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FT9', 'FC5', 'FC1', 'FC2', 'FC6', 'FT10', 'T7', 'C3', 'Cz', 'C4', 'T8', 'TP9', 'CP5', 'CP1', 'CP2', 'CP6', 'TP10', 'P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'Oz', 'O2', 'AFz', 'FCz']
    data = np.zeros((len(ch_names), n), dtype=np.float32)
    for i in range(len(ch_names)):
        data[i] = 20e-6 * (np.sin(2*np.pi*10*t + i) + 0.5*rng.standard_normal(n))
    info = mne.create_info(ch_names, sfreq, "eeg")
    info.set_montage("standard_1005")
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.save(path, overwrite=True, verbose=False)

recording = load_recording(str(path), modality="eeg")


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime

runtime = BrainRuntime()
handle = runtime.load("luna-large", device=DEVICE)

result = handle.encode(recording, channels=['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FT9', 'FC5', 'FC1', 'FC2', 'FC6', 'FT10', 'T7', 'C3', 'Cz', 'C4', 'T8', 'TP9', 'CP5'])

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("emb[0,:4]  ", out["embeddings"].reshape(-1)[:4])
