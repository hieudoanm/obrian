# CortexMAE — fMRI

CortexMAE (MedARC; ICML 2026): Vision-Transformer MAE pretrained on HCP-YA fMRI across multiple input spaces. This adapter exposes the cortex_mae_parcel variant — Schaefer-400 parcellated BOLD timeseries, per-parcel z-scored, encoded via run_embedding (CLS + register + patch embeddings per temporal window). Weights: ViT backbone checkpoint from medarc/CortexMAE (~1.2 GB). fMRI only.

Weights: https://huggingface.co/medarc/CortexMAE — fetched by `obrian pull cortexmae`.

## Install

```bash
uv tool install 'obrian[hf,models,cortexmae]'
obrian pull cortexmae
```

## Input requirements

- Parcellated fMRI time series (`.npy`) or 4-D volume via `from_array`.
- Example input uses **400 channels**.
- Runnable example: `examples/models/single/cortexmae.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/cortexmae.py`).

## Run

```bash
obrian run cortexmae -i recording.npy -m fmri
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
