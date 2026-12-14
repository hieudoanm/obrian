# geonirs-large — runnable OBrian example (converted from the retired
# examples/models/single/geonirs-large.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/braindecode/geonirs-large.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import mne
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "fnirs_20pairs_120s_10hz_raw.fif"

if not path.exists():
    sfreq, n_pairs, n = 10.0, 20, int(10 * 120)
    t = np.arange(n) / sfreq
    rng = np.random.default_rng(42)
    # interleaved HbO/HbR pairs; loc[3:9] = source then detector (optodes)
    names = []
    for i in range(1, n_pairs + 1):
        names += [f"HbO_{i}", f"HbR_{i}"]
    types = ["hbo" if "HbO" in nm else "hbr" for nm in names]
    data = np.zeros((len(names), n), dtype=np.float32)
    for i in range(len(names)):
        pink = np.convolve(rng.standard_normal(n), np.ones(5) / 5, mode="same")
        data[i] = (pink * 1e-4
                   + 5e-5 * np.sin(2 * np.pi * 0.1 * t + i)
                   + rng.standard_normal(n) * 1e-5)
    info = mne.create_info(names, sfreq, types)
    # optode layout on a 5x4 grid, ~30 mm spacing, z=0
    for i, ch in enumerate(info["chs"]):
        pair = i // 2
        src = np.array([pair % 5 * 0.03 - 0.06, pair // 5 * 0.03 - 0.02, 0.0])
        det = src + np.array([0.0, 0.0, 0.03])
        loc = np.zeros(12)
        loc[:3] = src
        loc[3:6] = src
        loc[6:9] = det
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
handle = runtime.load("geonirs-large", device=DEVICE)

recording = load_recording(str(path), modality="fnirs")
result = handle.encode(recording)


out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("duration:  ", result["metadata"]["duration_seconds"], "s")
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
