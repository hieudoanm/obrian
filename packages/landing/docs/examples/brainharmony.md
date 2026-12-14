# BrainHarmony — fMRI

Brain-Harmony / BrainHarmonix (NeurIPS 2025): a multimodal brain foundation model whose fMRI encoder is a ViT-Base JEPA transformer (12 layers, 768-d, 12 heads, 85.2M params) over Schaefer-400 parcellated series. Positional embeddings are purely spatial (sincos over ROI index plus learned brain-gradient / geometric-harmonics projections), so any length that is a multiple of the 48-frame patch size encodes. The obrian adapter is a clean PyTorch port reproducing the inference contract of hzlab/Brain-Harmony.

Weights: https://huggingface.co/eugenehp/BrainHarmony — fetched by `obrian pull brainharmony`. Licence note: the HF metadata says MIT while the project badge says CC BY-NC-SA — obrian documents the stricter reading; treat as non-commercial.

## Install

```bash
uv tool install 'obrian[hf,models,brainharmony]'
obrian pull brainharmony
```

## Input requirements

- Schaefer-400 parcellated series `(400, T)` as `.npy` — or a voxel `.nii.gz` parcellated on the fly with `--parcellate schaefer400`.
- **T must be a multiple of 48** (the temporal patch size).
- Per-ROI z-score preprocessing is applied adapter-side and recorded in provenance.
- Runnable example: `examples/models/single/brainharmony.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/brainharmony.py`).

## Run

```bash
obrian run brainharmony -i recording.nii.gz -m fmri --parcellate schaefer400
```

## Expected output

Mean-pooled 768-d embedding plus the native ROI-major token tensor. Run the example script for exact shapes on your hardware.

## Gotchas

- Non-multiple-of-48 lengths are rejected — crop or pad the series yourself; the adapter never silently truncates.
- Upstream's optional dataset-level robust scaling is documented but not applied — the required statistics do not ship with the weights.
