# STEEGFormer Small — EEG

STEEGFormer-small is a masked-autoencoder EEG transformer (~25M params). **128 Hz, exactly 22 channels**, ~7.8 s windows; 0.1-60 Hz band-pass + per-channel z-score per the paper's appendix.

Channel names resolve into the checkpoint's published 145-slot positional vocabulary, so any 22-electrode selection works — names are matched case-insensitively and mapped to embedding slots at encode time.

Checkpoint: `braindecode/STEEGFormer-small`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull steegformer-small
```

## Input requirements

- Modality `eeg`; **exactly 22 channels** (fixed count, any names — select with `channels=[...]` or let the first 22 EEG channels be used)
- Resampled to 128 Hz automatically
- Minimum duration: **7.8 s** (1000 samples at 128 Hz)
- Scaling: per-channel z-score; band-pass 0.1-60 Hz (the paper's 64 Hz edge equals the 128 Hz Nyquist, so 60 Hz is used)

## Run

```bash
obrian run steegformer-small -i recording.fif -m eeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [15, 512]   # 120 s recording -> 15 windows
```

## Gotchas

- Exactly 22 channels are required — recordings with fewer must be rejected; pick a 22-electrode subset via `channels=`.
- For largeV2 the channel vocabulary is unpublished (256 HBN slots), so channel-position embeddings fall back to input order.
