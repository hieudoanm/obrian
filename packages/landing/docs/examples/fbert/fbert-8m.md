# F-BERT-8M — fMRI

F-BERT-8M (Marraffini et al.): a compact Transformer encoder for parcellated fMRI time series, pretrained by kernel alignment to filtered connectomes on ~4,000 h of resting-state and task fMRI from 162 datasets. Input is a (450, T) ROI series — Schaefer-400 cortex + Tian-S3 subcortical, band-passed 0.01-0.08 Hz and z-scored per ROI. A linear projection embeds each timepoint, a learnable summary token is prepended, sinusoidal positional encoding allows arbitrary recording lengths, and a 8-layer TransformerEncoder produces a 384-d summary-token embedding usable with frozen linear probes. fMRI only. NOTE: upstream code is not public — this adapter is a clean-room reimplementation validated against the released state dict (GELU FFN, post-norm blocks, sinusoidal PE on all positions assumed).

Weights: https://huggingface.co/Marraffini-Giovanni/fbert-8m — fetched by `obrian pull fbert-8m`.

## Install

```bash
uv tool install 'obrian[hf,models,fbert]'
obrian pull fbert-8m
```

## Input requirements

- Parcellated fMRI time series (`.npy`) or 4-D volume via `from_array`.
- Example input uses **450 channels**.
- Runnable example: `examples/models/single/fbert/fbert-8m.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/fbert/fbert-8m.py`).

## Run

```bash
obrian run fbert-8m -i recording.npy -m fmri
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
