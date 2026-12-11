# MtReNIRS — fNIRS

MtReNIRS (Montage-aligned transferable Representations for fNIRS, ~1.2M params): one token per 10 s window per chromophore channel, tagged with canonical position + chromophore.

Checkpoint: `braindecode/mtrenirs-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull mtrenirs
```

## Input requirements

- Modality `fNIRS`; any HbO/HbR pairs
- Resampled to 10 Hz automatically
- Window: **10 s (100 samples = one token window)**
- Scaling: 0.01-0.5 Hz band-pass + per-channel z-score (documented)
- **Needs channel positions**: `loc[:3]` in metres — use an MNE/SNIRF file, not `.npy`.
- Assumes concentration channels (OD -> mBLL already applied upstream).

## Run

```bash
obrian run mtrenirs -i recording.fif -m fNIRS
```

## Expected output

Pooled foundation features per window (verified on MPS):

```
shape:  [12, 5120]    # 120 s recording -> 12 windows
```

## Gotchas

- Upstream aligns each S-D pair to a canonical 10-05 slot before reading `loc[:3]`; OBrian passes the recorded position instead (documented deviation).
- Channels without positions are dropped from attention, not crashed.
- Channels are paired by name and interleaved automatically.
