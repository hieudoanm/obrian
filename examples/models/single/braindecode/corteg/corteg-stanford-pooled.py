# corteg-stanford-pooled — runnable OBrian example (converted from the retired
# examples/models/single/corteg-stanford-pooled.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/braindecode/corteg-stanford-pooled.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import mne
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "ieeg_8ch_120s_250hz_corteg.fif"

if not path.exists():
    sfreq, n = 250, 250 * 120
    t = np.arange(n) / sfreq
    rng = np.random.default_rng(11)
    ch_names = [f"grid{i}" for i in range(1, 9)]  # 2x4 grid of contacts
    data = np.zeros((len(ch_names), n), dtype=np.float32)
    for i in range(len(ch_names)):
        pink = np.convolve(rng.standard_normal(n), np.ones(25) / 25, mode="same")
        data[i] = (pink * 3e-5
                   + 20e-6 * np.sin(2 * np.pi * 10 * t + i)
                   + rng.standard_normal(n) * 5e-6)
    info = mne.create_info(ch_names, sfreq, "seeg")
    # MNI-ish positions (metres): two rows of four contacts, ~10 mm pitch
    for i, ch in enumerate(info["chs"]):
        loc = np.zeros(12)
        loc[:3] = [0.02 + (i % 4) * 0.01, 0.06 - (i // 4) * 0.012, 0.09]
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
handle = runtime.load("corteg-stanford-pooled", device=DEVICE)

recording = load_recording(str(path), modality="ieeg")
result = handle.encode(recording)


out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("duration:  ", result["metadata"]["duration_seconds"], "s")
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
