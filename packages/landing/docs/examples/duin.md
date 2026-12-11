# DuIN — iEEG

DuIN is a dual-path sEEG model for speech decoding (~105M params). **1000 Hz, 3 s windows**, 10 bipolar channels, per-channel z-score input.

The released weights are **single-subject** — they expect that subject's implant geometry; arbitrary montages are out-of-distribution.

Checkpoint: `braindecode/duin-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull duin
```

## Input requirements

- Modality `ieeg`; any 10 channels (fixed count)
- Resampled to 1000 Hz automatically
- Minimum duration: **3 s** (3000 samples at 1000 Hz)
- Scaling: per-channel z-score

## Run

```bash
obrian run duin -i recording.fif -m ieeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [40, 4800]  # 120 s recording -> 40 windows
```

## Gotchas

- Single-subject checkpoint: results on other subjects' implants are not meaningful — treat as a research artifact, not a general encoder.
- sEEG depth contacts (`seeg`/`dbs` types pick up via the ieeg kind).
