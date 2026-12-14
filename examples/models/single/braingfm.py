# braingfm — runnable OBrian example (converted from the retired
# examples/models/single/braingfm.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/braingfm.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "fc_schaefer100.npy"

if not path.exists():
    rng = np.random.default_rng(0)
    # Schaefer-100 parcels x 400 TRs -> Pearson FC matrix
    ts = rng.standard_normal((100, 400)).astype(np.float32)
    ts = (ts - ts.mean(axis=1, keepdims=True)) / ts.std(axis=1, keepdims=True)
    fc = np.corrcoef(ts).astype(np.float32)
    np.fill_diagonal(fc, 1.0)
    np.save(path, fc)
    print("created", path, fc.shape)
else:
    print("reusing", path)


# ── cell 2 ─────────────────────────────────────────────


from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("braingfm", device=DEVICE)

recording = load_recording(str(path), modality="fmri")
result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("duration:  ", result["metadata"]["duration_seconds"], "s")
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
print("preprocessing:", result["provenance"]["preprocessing"])
