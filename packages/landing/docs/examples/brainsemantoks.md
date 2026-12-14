# Brain-Semantoks — fMRI

Brain-Semantoks (Sam Gijsen et al.; DINO-style self-supervised fMRI model): CNN-TF tokenizer + ViT encoder over network-grouped ROI timeseries. Expects 457 concatenated ROIs — Schaefer-400 in 7-network ordering + Tian-3 (50) + Buckner-7 (7) — at TR 2.0 s, per-ROI z-scored, encoded in fixed 100-TR crops. Returns 1536-d cls_avg embeddings per crop (mean-pooled across windows by the adapter). fMRI only.

Weights: https://huggingface.co/SamGijsen/Brain-Semantoks — fetched by `obrian pull brainsemantoks`.

## Install

```bash
uv tool install 'obrian[hf,models,brainsemantoks]'
obrian pull brainsemantoks
```

## Input requirements

- Parcellated fMRI time series (`.npy`) or 4-D volume via `from_array`.
- Example input uses **457 channels**.
- Runnable example: `examples/models/single/brainsemantoks.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/brainsemantoks.py`).

## Run

```bash
obrian run brainsemantoks -i recording.npy -m fmri
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
