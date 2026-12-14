# mvpformer-m-pretrained — runnable OBrian example (converted from the retired
# examples/models/single/mvpformer-m-pretrained.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/braindecode/mvpformer-m-pretrained.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import mne
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "ieeg_40ch_120s_1000hz_raw.fif"

if not path.exists():
    sfreq, n = 1000, 1000 * 120
    t = np.arange(n) / sfreq
    rng = np.random.default_rng(7)
    ch_names = [f"AD{i}" for i in range(1, 21)] + [f"AH{i}" for i in range(1, 21)]
    data = np.zeros((len(ch_names), n), dtype=np.float32)
    for i in range(len(ch_names)):
        pink = np.convolve(rng.standard_normal(n), np.ones(100) / 100, mode="same")
        data[i] = (pink * 2e-5
                   + 30e-6 * np.sin(2 * np.pi * 5 * t + i * 0.7)
                   + 15e-6 * np.sin(2 * np.pi * (80 + i)))
    info = mne.create_info(ch_names, sfreq, "seeg")
    raw = mne.io.RawArray(data, info)
    raw.save(path, overwrite=True, verbose="ERROR")
    print("created", path)
else:
    print("reusing", path)


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("mvpformer-m-pretrained", device=DEVICE)

recording = load_recording(str(path), modality="ieeg")
result = handle.encode(recording, channels=["AD1", "AD2", "AD3", "AD4", "AD5", "AD6", "AD7", "AD8", "AD9", "AD10", "AD11", "AD12", "AD13", "AD14", "AD15", "AD16", "AH1", "AH2", "AH3", "AH4", "AH5", "AH6", "AH7", "AH8", "AH9", "AH10", "AH11", "AH12", "AH13", "AH14", "AH15", "AH16"])


out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("duration:  ", result["metadata"]["duration_seconds"], "s")
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
