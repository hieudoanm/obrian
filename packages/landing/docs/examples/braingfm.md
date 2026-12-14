# BrainGFM — fMRI

BrainGFM (Wei et al., ICLR 2026): graph foundation model for brain connectomes — UGFormer + MoE-GCN encoder over functional-connectivity graphs with parcellation and disease prompt tokens. This adapter exposes the self-supervised pretrained checkpoint (Schaefer-100 FC matrices, disease_type 'none') and returns the 512-d graph embedding. fMRI connectivity input — callers supply the FC matrix themselves.

Weights: https://github.com/weixinxu666/BrainGFM/tree/main/checkpoint — fetched by `obrian pull braingfm`.

## Install

```bash
uv tool install 'obrian[hf,models,braingfm]'
obrian pull braingfm
```

## Input requirements

- Parcellated fMRI time series (`.npy`) or 4-D volume via `from_array`.
- Example input uses **100 channels**.
- Runnable example: `examples/models/single/braingfm.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/braingfm.py`).

## Run

```bash
obrian run braingfm -i recording.npy -m fmri
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
