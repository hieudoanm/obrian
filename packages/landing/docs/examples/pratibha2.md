# Pratibha2 — EEG

Pratibha2 is a position-aware EEG model (~93M params) that injects 3-D electrode geometry into a transformer. **200 Hz, fixed 19-channel 10-20 montage** (Fp1..O2), **5 s windows**; the model z-scores each channel per window internally, so input scale does not matter.

Checkpoint: `braindecode/pratibha2-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull pratibha2
```

## Input requirements

- Modality `eeg`; all 19 montage channels matched by name (reordered automatically)
- Resampled to 200 Hz automatically
- Minimum duration: **5 s** (1000 samples at 200 Hz)
- Scaling: none — internal per-channel z-score per window

## Run

```bash
obrian run pratibha2 -i recording.fif -m eeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [24, 512]   # 120 s recording -> 24 windows
```

## Gotchas

- Fixed 19-channel 10-20 montage — recordings need all 19 named electrodes (standard 10-20 coverage).
- Position awareness uses the montage geometry baked into the checkpoint; non-standard caps still work if named per 10-20.
