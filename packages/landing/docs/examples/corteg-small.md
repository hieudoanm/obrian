# CORTEG-Small — iEEG

CORTEG-Small intracranial EEG foundation model (~25M params): low-frequency + high-gamma streams over a spatial adapter. OBrian feeds the low-frequency stream only (the 70-200 Hz envelope cannot be reproduced after single-rate resampling) — the documented ablation path.

Checkpoint: `braindecode/corteg-small-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull corteg-small
```

## Input requirements

- Modality `iEEG`; exactly 8 channels, any names
- Resampled to 128 Hz automatically
- Window: **1 s (128 samples)**
- Scaling: per-channel z-score (documented stream norm)
- **Needs electrode positions**: `loc[:3]` in metres (MNI-ish) — use an MNE file, not `.npy`.

## Run

```bash
obrian run corteg-small -i recording.fif -m iEEG
```

## Expected output

Layer-normalized patch tokens per window (verified on MPS):

```
shape:  [120, 64, 512]    # 120 s recording -> 120 windows
```

## Gotchas

- Exactly 8 iEEG channels required.
- Positions come from `loc[:3]`; missing locs raise a clear error.
- High-gamma stream `x_hi` is skipped — output is the low-frequency-only ablation, not the full two-stream model.
