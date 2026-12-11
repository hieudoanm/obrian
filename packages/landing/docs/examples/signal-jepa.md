# Signal-JEPA (62-ch) — EEG

Signal-JEPA channel-aligned variant (~3.5M params): the channel embedding table is aligned to the 62-channel pretraining montage. **128 Hz, 2 s windows.**

Checkpoint: `braindecode/signal-jepa`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull signal-jepa
```

## Input requirements

- Modality `eeg`; fixed 62-channel pretrain montage, matched by name (case-insensitive)
- Resampled to 128 Hz automatically; 0.5-40 Hz band-pass
- Minimum duration: **2 s** (256 samples at 128 Hz)
- Scaling: volts -> microvolts

## Run

```bash
obrian run signal-jepa -i recording.fif -m eeg
```

## Expected output

Per-token contextual features per window (verified on MPS):

```
shape:  [60, 62, 64]    # 120 s recording -> 60 windows x 62 ch x 64 tokens
```

## Gotchas

- All 62 montage channels must be present — the vocab includes non-standard names like `FTT9h`/`TPP10h`.
- Output is per-channel tokens, not a pooled vector.
