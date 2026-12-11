# GeoNIRS-Base — fNIRS

GeoNIRS-Base fNIRS foundation model (~4.4M params): geometry-aware transformer over HbO/HbR pairs with a latent compressor. **5 Hz, 30 s windows.**

Checkpoint: `braindecode/geonirs-base-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull geonirs-base
```

## Input requirements

- Modality `fnirs`; any even number of HbO/HbR channel pairs
- Resampled to 5 Hz automatically
- Minimum duration: **30 s** (150 samples at 5 Hz; must be a multiple of patch_size=10)
- Scaling: per-chromophore z-score pooled over channels+time (adapter-chosen)

## Run

```bash
obrian run geonirs-base -i recording.fif -m fnirs
```

## Expected output

Flattened foundation features per window (verified on MPS):

```
shape:  [4, 30720]    # 120 s recording -> 4 windows
```

## Gotchas

- Requires fNIRS channel positions (`loc[3:9]` source/detector) — use an MNE/SNIRF file, not `.npy`.
- Channels are paired by name (HbO_i/HbR_i) and interleaved automatically.
