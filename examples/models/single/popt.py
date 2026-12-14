# popt — runnable OBrian example (converted from the retired
# examples/models/single/popt.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/popt.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
from obrian import BrainRecording

rng = np.random.default_rng(7)
# 20 electrodes x 8 s @ 2048 Hz of broadband noise
arr = rng.standard_normal((20, 2048 * 8)).astype(np.float32) * 1e-6

recording = BrainRecording.from_array(
    arr,
    modality="ieeg",
    sampling_rate=2048.0,
    channel_names=[f"E{i}" for i in range(20)],
)
print("recording:", arr.shape, "@ 2048 Hz, 20 electrodes")


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime

runtime = BrainRuntime()
handle = runtime.load("popt", device=DEVICE)
result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
