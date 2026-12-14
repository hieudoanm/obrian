# brain-jepa — runnable OBrian example (converted from the retired
# examples/models/single/brain-jepa.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/brain-jepa.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import json
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "fmri_roi_450_200.npy"

if not path.exists():
    rng = np.random.default_rng(0)
    ts = rng.standard_normal((450, 200)).astype(np.float32)
    np.save(path, ts)
    path.with_suffix(".npy.json").write_text(json.dumps({
        "sampling_rate": 0.5, "modality": "fmri", "units": "raw"}))
    path


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("brain-jepa", device=DEVICE)

recording = load_recording(str(path), modality="fmri")
result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("tokens:    ", out["tokens"].shape)
print("emb[0,:4]  ", out["embeddings"].reshape(-1)[:4])
print("preprocessing:", result["provenance"]["preprocessing"])
