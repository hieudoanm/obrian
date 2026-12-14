# eeg-x — runnable OBrian example (converted from the retired
# examples/models/single/eeg-x.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/eeg-x.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import json
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "eeg_tuh19_2560samp.npy"

if not path.exists():
    rng = np.random.default_rng(0)
    # TUH 19-site montage @ 256 Hz, 10 s
    ch_names = ['Fp1','F7','F3','Fz','F4','F8','Fp2','T3','C3','Cz','C4','T4','T5','P3','Pz','P4','T6','O1','O2']
    eeg = (rng.standard_normal((len(ch_names), 2560)) * 20e-6).astype(np.float32)
    np.save(path, eeg)
    path.with_suffix(".npy.json").write_text(json.dumps({
        "sampling_rate": 256, "modality": "eeg", "units": "V",
        "channel_names": ch_names}))
    print("created", path, eeg.shape)
else:
    print("reusing", path)


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("eeg-x", device=DEVICE)

recording = load_recording(str(path), modality="eeg")
result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("emb[0,:4]  ", out["embeddings"].reshape(-1)[:4])
print("preprocessing:", result["provenance"]["preprocessing"])
