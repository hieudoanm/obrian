# Brain-JEPA — fMRI

Brain-JEPA (Eric-LRL et al., NeurIPS 2024 Spotlight): a brain-dynamics foundation model for parcellated fMRI. A ViT-Base encoder (12 layers, 768-d, 12 heads, ~86M params) embeds 450-ROI time series — 50 Tian Scale III subcortical + 400 Schaefer cortical ROIs in canonical order — using 16-TR temporal patches (4500 tokens), brain-gradient positional embeddings and RoPE-free sincos temporal structure, pretrained on UK Biobank resting-state fMRI with spatiotemporal JEPA masking. Input is downsampled to 160 frames and globally z-scored upstream-style. fMRI only. NOTE: weights are the safetensors conversion by eugenehp/brainjepa (MIT); this adapter is a clean-room PyTorch reimplementation of the encoder mirroring the brainjepa-rs reference port (predictor/target_encoder unused).

Weights: https://huggingface.co/eugenehp/brainjepa — fetched by `obrian pull brain-jepa`.

## Install

```bash
uv tool install 'obrian[hf,models,brainjepa]'
obrian pull brain-jepa
```

## Input requirements

- Parcellated fMRI time series (`.npy`) or 4-D volume via `from_array`.
- Example input uses **450 channels**.
- Runnable example: `examples/models/single/brain-jepa.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/brain-jepa.py`).

## Run

```bash
obrian run brain-jepa -i recording.npy -m fmri
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
