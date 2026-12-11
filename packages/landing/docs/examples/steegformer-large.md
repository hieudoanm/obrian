# STEEGFormer Large — EEG

STEEGFormer-large is the ~302M-parameter masked-autoencoder EEG transformer. **128 Hz, exactly 22 channels**, ~7.8 s windows; 0.1-60 Hz band-pass + per-channel z-score.

Channel names resolve into the published 145-slot positional vocabulary (case-insensitive), so any 22-electrode selection works.

Checkpoint: `braindecode/STEEGFormer-large`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull steegformer-large
```

## Input requirements

- Modality `eeg`; **exactly 22 channels** (any names)
- Resampled to 128 Hz automatically
- Minimum duration: **7.8 s**
- Scaling: per-channel z-score; band-pass 0.1-60 Hz

## Run

```bash
obrian run steegformer-large -i recording.fif -m eeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [15, 1024]  # 120 s recording -> 15 windows
```

## Gotchas

- Exactly 22 channels required; largest of the published-vocabulary variants — expect slower CPU inference than small/base.
