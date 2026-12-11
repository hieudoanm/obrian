# CORTEG Stanford Pooled — iEEG

CORTEG authors' Stanford model (finger flexion, nine patients pooled, LoRA folded, ~25M params). Same contract as `corteg-small`.

Checkpoint: `braindecode/corteg-stanford-pooled`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull corteg-stanford-pooled
```

## Input requirements

- Modality `iEEG`; exactly 8 channels, any names
- Resampled to 128 Hz automatically
- Window: **1 s (128 samples)**
- Scaling: per-channel z-score (documented stream norm)
- **Needs electrode positions**: `loc[:3]` in metres (MNI-ish) — use an MNE file, not `.npy`.

## Run

```bash
obrian run corteg-stanford-pooled -i recording.fif -m iEEG
```

## Expected output

Layer-normalized patch tokens per window (verified on MPS):

```
shape:  [120, 64, 512]    # 120 s recording -> 120 windows
```

## Gotchas

- Exactly 8 iEEG channels required.
- Positions come from `loc[:3]`; missing locs raise a clear error.
- High-gamma stream `x_hi` is skipped — output is the low-frequency-only ablation.
