# mnemodyn-orion-450-ukbiobank — runnable OBrian example.
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/mnemodyn/mnemodyn-orion-450-ukbiobank.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import json
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "bold_450roi_490tp.npy"

if not path.exists():
    rng = np.random.default_rng(0)
    # 450 parcels x 490 timepoints, per-parcel z-scored like real BOLD
    bold = rng.standard_normal((450, 490)).astype(np.float32)
    bold = (bold - bold.mean(axis=1, keepdims=True)) / bold.std(axis=1, keepdims=True)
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
handle = runtime.load("mnemodyn-orion-450-ukbiobank", device=DEVICE)

recording = load_recording(str(path), modality="fmri")
result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("duration:  ", result["metadata"]["duration_seconds"], "s")
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
