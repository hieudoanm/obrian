# brainlm — runnable OBrian example (converted from the retired
# examples/models/single/brainlm.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/brainlm.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "bold_a424.npy"

if not path.exists():
    rng = np.random.default_rng(0)
    # 424 A424 parcels x 400 TRs, per-parcel z-scored like real BOLD
    bold = rng.standard_normal((424, 400)).astype(np.float32)
    bold = (bold - bold.mean(axis=1, keepdims=True)) / bold.std(axis=1, keepdims=True)
    np.save(path, bold)
    print("created", path, bold.shape)
else:
    print("reusing", path)


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("brainlm", device=DEVICE)

recording = load_recording(str(path), modality="fmri")
result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("duration:  ", result["metadata"]["duration_seconds"], "s")
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
