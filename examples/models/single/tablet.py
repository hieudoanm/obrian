# tablet — runnable OBrian example.
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/tablet.py
# NOTE: cost scales with frames — T=2 means 2x3x96 = 576 DC-AE slice encodings.
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")

import numpy as np
from obrian import BrainRecording

rng = np.random.default_rng(42)
# (T, D, H, W) voxel fMRI — small random volume; padded to 96^3 internally
vol = (rng.standard_normal((2, 64, 64, 64)).astype(np.float32) * 100 + 500)
recording = BrainRecording.from_array(vol, sampling_rate=1.0, modality="fmri")

from obrian import BrainRuntime

runtime = BrainRuntime()
handle = runtime.load("tablet", device=DEVICE)

result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("emb[0,:4]  ", out["embeddings"].reshape(-1)[:4])
