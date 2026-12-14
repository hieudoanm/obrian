# fMRI-LM (stage-1 tokenizer) — fMRI

fMRI-LM (Wei et al., 2025) stage-1 fMRI tokenizer: a VQ-ViT that maps 450-ROI parcellated BOLD timeseries (Schaefer-400 + Tian-S3 ordering, TR 2.0 s) into discrete codebook tokens for the downstream Qwen3 LLM. This adapter implements the brain->token direction only (stage-1 `vq-contrastive` checkpoint); the stage-2 language model is not included. Input is robust z-scored per ROI and cut into fixed 160-TR windows; returns 768-d mean-pooled encoder features plus VQ codebook indices per window. fMRI only.

Weights: https://huggingface.co/stanjsx/fMRI-LM-B-Qwen3-0.6B — fetched by `obrian pull fmri-lm`.

## Install

```bash
uv tool install 'obrian[hf,models,fmri-lm]'
obrian pull fmri-lm
```

## Input requirements

- Parcellated fMRI time series (`.npy`) or 4-D volume via `from_array`.
- Example input uses **450 channels**.
- Runnable example: `examples/models/single/fmri-lm.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/fmri-lm.py`).

## Run

```bash
obrian run fmri-lm -i recording.npy -m fmri
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
