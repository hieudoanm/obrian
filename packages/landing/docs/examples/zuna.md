# ZUNA — EEG

ZUNA1.1 (~172M params, EEG masked-autoencoder foundation model): channel+time patch tokens over a fixed 19-channel montage.

Checkpoint: `braindecode/ZUNA`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull zuna
```

## Input requirements

- Modality `EEG`; fixed 19-channel montage, matched by name
- Resampled to 256 Hz automatically
- Window: **1.5 s (384 samples; capped to stay under the model's max_seqlen=256 token budget)**
- Scaling: 0.5 Hz high-pass + per-window average reference and per-channel z-score (upstream pipeline)

## Run

```bash
obrian run zuna -i recording.fif -m EEG
```

## Expected output

Per-channel encoder features per window (verified on MPS):

```
shape:  [80, 19, 32]    # 120 s recording -> 80 windows
```

## Gotchas

- All 19 montage channels must be present (Fp1..O2 colin27 set, matched case-insensitively).
- Windows longer than ~1.6 s would exceed the model's 256-token sequence budget at 19 channels, so the window is capped at 1.5 s.
- Returns per-channel latents (19 x 32), not a single pooled vector.
