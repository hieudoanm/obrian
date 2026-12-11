# GeoNIRS-Large — fNIRS

GeoNIRS-Large fNIRS foundation model (~24M params): geometry-aware transformer over HbO/HbR pairs. Larger sibling of `geonirs-base` — same contract.

Checkpoint: `braindecode/geonirs-large-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull geonirs-large
```

## Input requirements

- Modality `fNIRS`; any even number of HbO/HbR channel pairs
- Resampled to 5 Hz automatically
- Window: **30 s (150 samples; must be a multiple of patch_size=10)**
- Scaling: per-chromophore z-score pooled over channels+time (adapter-chosen)

## Run

```bash
obrian run geonirs-large -i recording.fif -m fNIRS
```

## Expected output

Flattened foundation features per window (verified on MPS):

```
shape:  [4, 61440]    # 120 s recording -> 4 windows
```

## Gotchas

- Requires fNIRS channel positions (`loc[3:9]` source/detector) — use an MNE/SNIRF file, not `.npy`.
- Channels are paired by name (HbO_i/HbR_i) and interleaved automatically.
- Weights licence is `other` (no licence file in the GeoNIRS release).
