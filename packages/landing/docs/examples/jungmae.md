# JungMAE — fNIRS

JungMAE (Jung, Lee & An 2025, IEEE BCI) is a masked-autoencoder fNIRS foundation model; the weights are the encoder released with the GeoNIRS paper (Li et al. 2026). **5 Hz, 12 s windows, exactly 40 channels = 20 HbO/HbR source-detector pairs**, ~1.8M params.

The differentiator: the first fNIRS model in OBrian. Each HbO/HbR pair is a token sequence; the same encoder weights serve every pair.

Checkpoint: `braindecode/jungmae-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode,snirf] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull jungmae
```

## Input requirements

- Modality `fnirs`; **HbO/HbR concentration channels** (e.g. SNIRF `hbo`/`hbr` channel types, or `.npy` + sidecar with `HbO_*`/`HbR_*` names)
- Exactly **20 source-detector pairs (40 channels)** — channels are paired by name and interleaved as `[HbO_1, HbR_1, ...]`; pass `channels=[...]` to select pairs explicitly
- Resampled to 5 Hz automatically (recordings with NaN gaps should ideally already be at 5 Hz — resampling spreads NaNs)
- Minimum duration: **12 s** (60 samples at 5 Hz)
- Scale: each chromophore z-scored per recording over all valid channels and time points (the GeoNIRS paper's documented preparation); NaN is preserved — the model treats it as missing data

## Run

```bash
obrian run jungmae -i recording.snirf -m fnirs
```

## Expected output

One 23040-d feature vector per 12 s window — 20 pairs × 6 patches × 192 (verified on MPS):

```
shape:  [10, 23040]    # 120 s recording -> 10 windows
```

## Gotchas

- Pairing is name/type based: channels must be identifiable as HbO or HbR (MNE `hbo`/`hbr` types win; otherwise names must contain `hbo`/`hbr`).
- `fnirs_od` and `fnirs_cw_amplitude` channels are **not** accepted — convert to concentration (HbO/HbR) first.
- Weights licence is `other` (GeoNIRS release has no licence file) — check the upstream terms before commercial use.
