# meggpt — runnable OBrian example (converted from the retired
# examples/models/single/meggpt.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/meggpt.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
from obrian import BrainRecording

rng = np.random.default_rng(7)
# 52 Glasser parcels x 30 s @ 250 Hz of pink-ish noise + 10 Hz alpha
t = np.arange(250 * 30) / 250.0
arr = np.zeros((52, 250 * 30), dtype=np.float32)
for i in range(52):
    pink = np.convolve(rng.standard_normal(250 * 30), np.ones(20) / 20, mode="same")
    arr[i] = pink + 0.5 * np.sin(2 * np.pi * 10 * t + i)

recording = BrainRecording.from_array(
    arr,
    modality="meg",
    sampling_rate=250.0,
    channel_names=[f"parcel_{i}" for i in range(52)],
)
print("recording:", arr.shape, "@ 250 Hz, 52 parcels")


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime

runtime = BrainRuntime()
handle = runtime.load("meggpt", device=DEVICE)
result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
