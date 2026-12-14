# brainpro — runnable OBrian example (converted from the retired
# examples/models/single/brainpro.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/brainpro.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import json
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "eeg_19ch_2000samp.npy"

if not path.exists():
    rng = np.random.default_rng(0)
    # 19 channels x 2000 samples @ 200 Hz = 10 s; names from BrainPro's predefined montage
    ch_names = ['FP1','FP2','FZ','F3','F4','F7','F8','FC1','FC2','FC5','FC6','CZ','C3','C4','T7','T8','PZ','P3','P4']
    eeg = (rng.standard_normal((len(ch_names), 2000)) * 20e-6).astype(np.float32)
    np.save(path, eeg)
    path.with_suffix(".npy.json").write_text(json.dumps({
        "sampling_rate": 200, "modality": "eeg", "units": "V",
        "channel_names": ch_names}))
    print("created", path, eeg.shape)
else:
    print("reusing", path)


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("brainpro", device=DEVICE)

recording = load_recording(str(path), modality="eeg")
result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("emb[0,:4]  ", out["embeddings"].reshape(-1)[:4])
print("preprocessing:", result["provenance"]["preprocessing"])
