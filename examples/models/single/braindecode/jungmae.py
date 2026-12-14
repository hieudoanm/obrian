# jungmae — runnable OBrian example (converted from the retired
# examples/models/single/jungmae.ipynb notebook).
# Run from examples/models/:  OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/braindecode/jungmae.py
import os

DEVICE = os.environ.get("OBRIAN_DEVICE", "auto")


# ── cell 1 ─────────────────────────────────────────────

import numpy as np
import json
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
path = data_dir / "fnirs_40ch_120s_10hz.npy"
sidecar = data_dir / "fnirs_40ch_120s_10hz.npy.json"

if not path.exists():
    sfreq, n_pairs, n = 10.0, 20, int(10 * 120)
    t = np.arange(n) / sfreq
    rng = np.random.default_rng(42)
    # stacked layout: all HbO rows then all HbR rows
    names = [f"HbO_{i}" for i in range(1, n_pairs + 1)] + \
            [f"HbR_{i}" for i in range(1, n_pairs + 1)]
    data = np.zeros((len(names), n), dtype=np.float32)
    for i in range(len(names)):
        pink = np.convolve(rng.standard_normal(n), np.ones(5) / 5, mode="same")
        data[i] = (pink * 1e-4
                   + 5e-5 * np.sin(2 * np.pi * 0.1 * t + i)
                   + rng.standard_normal(n) * 1e-5)
    np.save(path, data)
    sidecar.write_text(json.dumps({
        "sampling_rate": sfreq,
        "modality": "fnirs",
        "units": "uM",
        "channel_names": names,
    }))
    print("created", path)
else:
    print("reusing", path)


# ── cell 2 ─────────────────────────────────────────────

from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("jungmae", device=DEVICE)

recording = load_recording(str(path), modality="fnirs")
result = handle.encode(recording)

out = result["output"]
print("model:     ", result["model"], result["model_version"])
print("device:    ", result["metadata"]["device"])
print("duration:  ", result["metadata"]["duration_seconds"], "s")
print("shape:     ", out["shape"])
print("dtype:     ", out["dtype"])
print("provenance:", {k: result["provenance"][k] for k in ("device", "modality", "input_format")})
