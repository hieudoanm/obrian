# BBL — MEG

BBL (Backbone for Brain Latents, ~41M params): a MEG foundation backbone with subject/dataset conditioning. **250 Hz, 0.5 s windows.**

Checkpoint: `braindecode/bbl-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull bbl
```

## Input requirements

- Modality `meg`; fixed 306-channel Elekta Neuromag montage in FIF order, matched by name
- Resampled to 250 Hz automatically; 0.1-120 Hz band-pass + 50/100 Hz notches
- Minimum duration: **0.5 s** (125 samples at 250 Hz)
- Scaling: per-channel median/IQR clip [-5,5] + per-window mean subtraction (authors' pipeline)

## Run

```bash
obrian run bbl -i recording.fif -m meg
```

## Expected output

Temporal encoder features per window (verified on MPS):

```
shape:  [400, 512, 4]    # 200 s recording -> 400 windows x 512 model_dim x 4 steps
```

## Gotchas

- Same 306-channel vocab as MEGXL — reuse its synthetic data recipe.
- Upstream band-pass is 0.1-125 Hz pre-downsample; the adapter applies 0.1-120 Hz post-resample (Nyquist limit) — documented deviation.
