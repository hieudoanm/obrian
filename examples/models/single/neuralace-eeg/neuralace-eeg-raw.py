# neuralace-eeg-raw — runnable OBrian example (converted from the retired
# examples/models/single/neuralace-eeg-raw.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/neuralace-eeg/neuralace-eeg-raw.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
from obrian import BrainRecording

sfreq, n = 256, 3072
rng = np.random.default_rng(42)
ch_names = ['Fp1','F3','C3','P3','O1','Fz','Cz','Pz','Oz','Fp2','F4','C4','P4','O2','F7','T3','T5','F8','T6']
data = (rng.standard_normal((len(ch_names), n)) * 30e-6).astype(np.float32)
recording = BrainRecording.from_array(data, sampling_rate=sfreq, channel_names=ch_names, modality="eeg")


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime

runtime = BrainRuntime()
handle = runtime.load("neuralace-eeg-raw", device=DEVICE)

result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("emb[0,:4]  ", out["embeddings"].reshape(-1)[:4])
print("tokens:    ", out["tokens"].shape)
