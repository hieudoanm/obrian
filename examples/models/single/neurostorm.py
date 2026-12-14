# neurostorm — runnable OBrian example (converted from the retired
# examples/models/single/neurostorm.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/neurostorm.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import json
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "fmri_vol_96_96_96_40.npy"

if not path.exists():
    rng = np.random.default_rng(0)
    # synthetic 96^3 x 40-frame volume; central "brain" box is nonzero foreground
    vol = np.zeros((96, 96, 96, 40), dtype=np.float32)
    vol[20:76, 20:76, 20:76, :] = rng.standard_normal((56, 56, 56, 40)).astype(np.float32)
    np.save(path, vol)
    path.with_suffix(".npy.json").write_text(json.dumps({
        "sampling_rate": 1.25, "modality": "fmri", "units": "zscore"}))
    print("created", path, vol.shape)
else:
    print("reusing", path)


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("neurostorm", device=DEVICE)

recording = load_recording(str(path), modality="fmri")
result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("emb[0,:4]  ", out["embeddings"].reshape(-1)[:4])
print("preprocessing:", result["provenance"]["preprocessing"])
