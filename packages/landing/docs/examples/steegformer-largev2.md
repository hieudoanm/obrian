# STEEGFormer LargeV2 — EEG

STEEGFormer-largeV2 (~302M params) uses a 256-slot HBN channel vocabulary whose electrode names are **not published**, so channel-position embeddings fall back to input channel order. **128 Hz, exactly 22 channels**, ~7.8 s windows; 0.1-60 Hz band-pass + per-channel z-score.

Checkpoint: `braindecode/STEEGFormer-largeV2`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull steegformer-largev2
```

## Input requirements

- Modality `eeg`; **exactly 22 channels** (any names)
- Resampled to 128 Hz automatically
- Minimum duration: **7.8 s**
- Scaling: per-channel z-score; band-pass 0.1-60 Hz

## Run

```bash
obrian run steegformer-largev2 -i recording.fif -m eeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [15, 1024]  # 120 s recording -> 15 windows
```

## Gotchas

- Channel order matters more than for small/base/large: without a published name vocabulary the model cannot remap electrodes, so feed channels in the montage order you want the position embeddings to see.
