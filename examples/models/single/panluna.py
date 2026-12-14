# panluna — runnable OBrian example (converted from the retired
# examples/models/single/panluna.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/panluna.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
from obrian import BrainRecording

sfreq, n = 256, 7680
rng = np.random.default_rng(42)
ch_names = ['Fp1','F7','F3','Fz','F4','F8','Fp2','T3','C3','Cz','C4','T4','T5','P3','Pz','P4','T6','O1','Oz','O2']
data = (rng.standard_normal((len(ch_names), n)) * 20e-6).astype(np.float32)
recording = BrainRecording.from_array(data, sampling_rate=sfreq, channel_names=ch_names, modality="eeg")


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime

runtime = BrainRuntime()
handle = runtime.load("panluna", device=DEVICE)

result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("emb[0,:4]  ", out["embeddings"].reshape(-1)[:4])
