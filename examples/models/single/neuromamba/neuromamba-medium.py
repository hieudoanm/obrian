# neuromamba-medium — runnable OBrian example.
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/neuromamba/neuromamba-medium.py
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
handle = runtime.load("neuromamba-medium", device=DEVICE)

recording = load_recording(str(path), modality="fmri")
result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("duration:  ", result["metadata"]["duration_seconds"], "s")
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
