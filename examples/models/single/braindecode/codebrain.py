# codebrain — runnable OBrian example (converted from the retired
# examples/models/single/codebrain.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/braindecode/codebrain.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import mne
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "eeg_19ch_120s_250hz_codebrain.fif"

if not path.exists():
    sfreq, n = 250, 250 * 120
    t = np.arange(n) / sfreq
    rng = np.random.default_rng(42)
    ch_names = ['C3', 'C4', 'Cz', 'F3', 'F4', 'Fp1', 'Fp2', 'F7', 'F8', 'Fz', 'O1', 'O2', 'P3', 'P4', 'Pz', 'T3', 'T4', 'T5', 'T6']
    data = np.zeros((len(ch_names), n), dtype=np.float32)
    for i in range(len(ch_names)):
        pink = np.convolve(rng.standard_normal(n), np.ones(50) / 50, mode="same")
        data[i] = (pink * 3e-5
                   + 20e-6 * np.sin(2 * np.pi * 10 * t + i)
                   + 10e-6 * np.sin(2 * np.pi * 20 * t))
    info = mne.create_info(ch_names, sfreq, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"),
                     on_missing="ignore")
    raw = mne.io.RawArray(data, info)
    raw.save(path, overwrite=True, verbose="ERROR")
    print("created", path)
else:
    print("reusing", path)


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("codebrain", device=DEVICE)

recording = load_recording(str(path), modality="eeg")
result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("duration:  ", result["metadata"]["duration_seconds"], "s")
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("preprocessing:", result["provenance"]["preprocessing"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
