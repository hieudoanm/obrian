# EEG-DINO Medium — EEG

EEG-DINO Medium is the larger variant of the DINOv2-style self-distilled encoder (Wang et al., MICCAI 2025), pretrained on the same >9,000 h TUEG corpus. **200 Hz, fixed 19-channel montage (Fp1..O2), 5 s windows**, ~34.4M params, BSD-3 weights.

Checkpoint: `braindecode/eegdino-medium-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull eegdino-medium
```

## Input requirements

- Identical to `eegdino-small`: all 19 montage channels, 200 Hz (auto-resampled), 5 s windows, microvolts / 100 scaling

## Run

```bash
obrian run eegdino-medium -i recording.fif -m eeg
```

## Expected output

One 512-d embedding per 5 s window (verified on MPS):

```
shape:  [24, 512]    # 120 s recording -> 24 windows
```

## Gotchas

- Same montage and preprocessing as `eegdino-small` — the only difference is capacity (16 vs 12 layers) and output width.
