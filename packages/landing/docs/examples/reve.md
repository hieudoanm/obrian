# REVE — EEG

REVE (El Ouahidi et al. 2025, arXiv:2510.21585) is a transformer EEG encoder whose **4-D positional encoding covers electrode (x, y, z) + time** — it handles arbitrary montages without a fixed channel count or canonical names. Pretrained on 60,000+ hours from 92 datasets / 25,000 subjects. **69M params**, weights under the REVE Responsible Use License v1.0 (research, commercial, educational and personal use permitted with attribution — check the licence before redistributing).

This is the runtime's first **position-aware** model: the adapter reads electrode coordinates from the MNE header and resolves them through braindecode's REVE position bank (10-20/10-10/10-05, BioSemi-128, EGI HydroCel-129 names, with `loc`-based nearest fallback).

Checkpoint: `brain-bzh/reve-base` (~277 MB).

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull reve
```

## Input requirements

- Modality `eeg`; **MNE file required** (`.fif`, `.edf`, `.bdf`, `.vhdr`) — `.npy` arrays are rejected because they carry no electrode positions
- **Any channel count, any names** — positions come from the header's `loc`/montage, not the name alone
- Resampled to **200 Hz** (fixed pretraining rate)
- Per-channel **z-score + clip at ±15σ** (the authors' documented norm)
- Processed in 60 s chunks; features concatenate along the patch axis

## Run

```bash
obrian run reve -i recording.fif -m eeg
# subset selection still works:
obrian run reve -i recording.fif -m eeg -c Fp1,Fp2,Fz,F3,Fz,F4,C3,Cz,C4,P3,Pz,P4
```

## Expected output

Per-channel patch tokens: `(batch, channels, patches, 512)`:

```
encoded reve with eeg
  device: mps
  shape:  [1, 20, 33, 512]   # 20 ch, ~33 one-second patches
  dtype:  float32
```

## Gotchas

- **Set a real montage before exporting.** If the file's `loc`s are all zeros, positions can't be resolved — apply `info.set_montage(...)` in MNE first. Non-standard names fall back to nearest-bank-position via `loc`.
- Very sparse montages (<4 channels) degrade sharply — the authors report near-chance on some tasks.
- The weights licence is custom (REVE Responsible Use v1.0), not OSI — fine for research/commercial use, but read it before redistribution.
