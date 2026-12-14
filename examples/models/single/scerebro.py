# scerebro — runnable OBrian example.
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/scerebro.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")

import numpy as np
from obrian import BrainRecording

sfreq, n = 200, 200 * 45
rng = np.random.default_rng(42)
ch_names = ['Fp1','Fp2','F7','F3','Fz','F4','F8','T7','C3','Cz','C4','T8','P7','P3','Pz','P4','P8','O1','O2']
data = (rng.standard_normal((len(ch_names), n)) * 20e-6).astype(np.float32)
recording = BrainRecording.from_array(data, sampling_rate=sfreq, channel_names=ch_names, modality="eeg")

from obrian import BrainRuntime

runtime = BrainRuntime()
handle = runtime.load("scerebro", device=DEVICE)

result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("emb[0,:4]  ", out["embeddings"].reshape(-1)[:4])
