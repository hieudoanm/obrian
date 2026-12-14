# diver-1s-small — runnable OBrian example (converted from the retired
# examples/models/single/diver-1s-small.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/braindecode/diver-1s-small.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import mne
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "ieeg_12ch_120s_500hz_diver.fif"

if not path.exists():
    sfreq, n = 500, 500 * 120
    t = np.arange(n) / sfreq
    rng = np.random.default_rng(13)
    ch_names = [f"sEEG{i:02d}" for i in range(1, 13)]
    data = np.zeros((len(ch_names), n), dtype=np.float32)
    for i in range(len(ch_names)):
        pink = np.convolve(rng.standard_normal(n), np.ones(50) / 50, mode="same")
        data[i] = (pink * 3e-5
                   + 20e-6 * np.sin(2 * np.pi * 10 * t + i)
                   + rng.standard_normal(n) * 5e-6)
    info = mne.create_info(ch_names, sfreq, "seeg")
    # depth-electrode trajectory positions (metres, MNI-ish)
    for i, ch in enumerate(info["chs"]):
        loc = np.zeros(12)
        loc[:3] = [-0.03 + (i % 4) * 0.02, -0.02 - (i // 4) * 0.015, 0.05 + i * 0.005]
        ch["loc"] = loc
    raw = mne.io.RawArray(data, info)
    raw.save(path, overwrite=True, verbose="ERROR")
    print("created", path)
else:
    print("reusing", path)


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("diver-1s-small", device=DEVICE)

recording = load_recording(str(path), modality="ieeg")
result = handle.encode(recording)


out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("duration:  ", result["metadata"]["duration_seconds"], "s")
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
