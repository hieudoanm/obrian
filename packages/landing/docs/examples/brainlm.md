# BrainLM — fMRI

BrainLM (van Dijk lab) is a ViT-MAE foundation model for fMRI dynamics. **111M params, 768-d CLS tokens per window**, code MIT / weights CC-BY-NC-ND 4.0 (no derivatives — embeddings only, don't fine-tune the weights).

This is the most specialized adapter: input must be **A424-parcellated, per-parcel normalized BOLD** as a `(424, n_timepoints)` array — not raw 4D volumes.

Checkpoint: `vandijklab/brainlm` (~1.5 GB after pruning unused variants).

## Install

```bash
uv tool install 'obrian[hf,models,brainlm] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull brainlm
```

## Preparing the input

You need a `(424, T)` float array — one row per A424 parcel, one column per TR. Parcel order does **not** matter: the adapter reorders parcels by the Y coordinate of `A424_Coordinates.dat` itself, matching the authors' tutorial.

```python
import numpy as np

# bold: (424, n_trs) float32, already parcel-normalized (e.g. z-scored)
np.save("bold_a424.npy", bold)
```

To get there from a 4D NIfTI: parcellate with nilearn/brainspace using the A424 atlas, then normalize each parcel's timeseries. That preprocessing is your responsibility — the runtime validates shape only.

## Input requirements

- Modality `fmri`, `.npy` (or `.npz` first member) only
- Shape exactly `(424, T)` with `T ≥ 200` TRs
- Non-overlapping windows of **200 TRs**; the remainder is dropped
- No channel selection — parcels are fixed by the atlas

## Run

```bash
obrian run brainlm -i bold_a424.npy -m fmri
```

Python:

```python
from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
handle = runtime.load("brainlm", device="auto")   # needs [brainlm] extra
rec = load_recording("bold_a424.npy", modality="fmri")
result = handle.encode(rec)
print(result["output"])   # {"shape": [n_windows, 768], "dtype": "float32"}
```

## Expected output

One 768-d CLS token per 200-TR window:

```
encoded brainlm with fmri
  device: mps
  shape:  [2, 768]     # 400 TRs -> 2 windows
  dtype:  float32
```

## Gotchas

- **Garbage in, embeddings out** — the adapter can't validate that your parcels are normalized or that rows correspond to A424. Wrong atlas or unnormalized data produces plausible-looking but meaningless vectors.
- The weights licence is CC-BY-NC-**ND**: use embeddings, don't redistribute modified checkpoints.
- Requires ≥200 TRs (~7 min at TR=2 s); shorter scans produce zero windows.
