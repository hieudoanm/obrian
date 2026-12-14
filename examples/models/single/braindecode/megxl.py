# megxl — runnable OBrian example (converted from the retired
# examples/models/single/megxl.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/braindecode/megxl.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import mne
from pathlib import Path
from obrian.models.adapters.megxl.adapter import _MEGXL_306 as NAMES

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "meg_306ch_200s_100hz_raw.fif"

if not path.exists():
    assert len(NAMES) == 306
    sfreq, n = 100.0, int(100 * 200)
    t = np.arange(n) / sfreq
    rng = np.random.default_rng(7)
    ch_types = (["mag"] * 102) + (["grad"] * 204)
    data = np.zeros((306, n), dtype=np.float32)
    for i in range(306):
        pink = np.convolve(rng.standard_normal(n), np.ones(20) / 20, mode="same")
        data[i] = (pink * 1e-12
                   + 2e-13 * np.sin(2 * np.pi * 10 * t + i)
                   + 1e-13 * np.sin(2 * np.pi * 20 * t))
    info = mne.create_info(list(NAMES), sfreq, ch_types)
    raw = mne.io.RawArray(data, info)
    raw.save(path, overwrite=True, verbose="ERROR")
    print("created", path)
else:
    print("reusing", path)


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("megxl", device=DEVICE)

recording = load_recording(str(path), modality="meg")
try:
    result = handle.encode(recording)
except Exception as e:
    # MEGXL's 306-channel transformer exceeds the MPS memory pool on hosted
    # runners; fall back to CPU so the adapter is still verified end-to-end.
    if DEVICE != "cpu" and "out of memory" in str(e).lower() and "mps" in str(e).lower():
        print("::warning::megxl OOM on MPS; retrying on CPU")
        handle.unload()
        handle = runtime.load("megxl", device="cpu")
        result = handle.encode(recording)
    else:
        raise

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("duration:  ", result["metadata"]["duration_seconds"], "s")
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
