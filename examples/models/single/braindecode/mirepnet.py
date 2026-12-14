# mirepnet — runnable OBrian example (converted from the retired
# examples/models/single/mirepnet.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/braindecode/mirepnet.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import mne
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "eeg_45ch_mirepnet_120s_250hz_raw.fif"

VOCAB = ("F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8 "
         "T7 C5 C3 C1 CZ C2 C4 C6 T8 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 "
         "P7 P5 P3 P1 PZ P2 P4 P6 P8").split()

if not path.exists():
    sfreq, n = 250, 250 * 120
    t = np.arange(n) / sfreq
    rng = np.random.default_rng(42)
    ch_names = VOCAB + ["FP1", "FP2", "OZ"]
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
handle = runtime.load("mirepnet", device=DEVICE)

recording = load_recording(str(path), modality="eeg")
result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("duration:  ", result["metadata"]["duration_seconds"], "s")
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
