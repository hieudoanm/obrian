# NeuroSTORM — fMRI

NeuroSTORM (CUHK-AIM-Group, MIT) 4D Swin+Mamba masked-autoencoder foundation model for task-fMRI volumes. OBrian exposes the MAE encoder: a (96, 96, 96, T) volume is cut into consecutive 20-frame clips, foreground voxels are z-normalised (upstream preprocessing_volume.py recipe), and the unmasked encoder token grid is mean-pooled to a 288-d embedding per clip. Upstream mamba_ssm (CUDA-only) is replaced by a pure-PyTorch selective-scan implementation vendored under obrian/vendor/neurostorm/. fMRI volumes only — parcellated ROI series are not valid input.

Weights: https://huggingface.co/zxcvb20001/NeuroSTORM — fetched by `obrian pull neurostorm`.

## Install

```bash
uv tool install 'obrian[hf,models,neurostorm]'
obrian pull neurostorm
```

## Input requirements

- Parcellated fMRI time series (`.npy`) or 4-D volume via `from_array`.
- Example input uses **96 channels**.
- Runnable example: `examples/models/single/neurostorm.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/neurostorm.py`).

## Run

```bash
obrian run neurostorm -i recording.npy -m fmri
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
