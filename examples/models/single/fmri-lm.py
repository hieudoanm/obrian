# fmri-lm — runnable OBrian example (converted from the retired
# examples/models/single/fmri-lm.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/fmri-lm.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import json
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "bold_450roi_320tr.npy"

if not path.exists():
    rng = np.random.default_rng(0)
    # 450 ROIs (Schaefer-400 + Tian-S3) x 320 TRs = 2 x 160-TR windows at TR=2 s
    bold = rng.standard_normal((450, 320)).astype(np.float32)
    np.save(path, bold)
    path.with_suffix(".npy.json").write_text(json.dumps({
        "sampling_rate": 0.5, "modality": "fmri", "units": "zscore"}))
    print("created", path, bold.shape)
else:
    print("reusing", path)


# ── cell 2 ─────────────────────────────────────────────


from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("fmri-lm", device=DEVICE)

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
