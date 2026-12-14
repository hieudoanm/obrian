# Brain-DiT — fMRI

Brain-DiT (REDMAO4869, MICCAI 2026) universal multi-state fMRI foundation model: a metadata-conditioned Diffusion Transformer (DiT) treating 424-ROI parcellated BOLD timeseries as a 2-D latent map (1, ROI, T). OBrian implements the upstream Stage-3 feature-extraction protocol: the recording is cut into non-overlapping 40-TR clips (raw values, upstream `zscore: false`), noise is added at timestep 100, the denoiser runs with null (unconditional) metadata conditioning, and mean-pooled tokens from capture layers -4/-2/-1 are concatenated into the embedding. fMRI only; ROI atlas AA424.

Weights: https://huggingface.co/BrainDiT/BrainDiT — fetched by `obrian pull braindit`.

## Install

```bash
uv tool install 'obrian[hf,models,braindit]'
obrian pull braindit
```

## Input requirements

- Parcellated fMRI time series (`.npy`) or 4-D volume via `from_array`.
- Example input uses **424 channels**.
- Runnable example: `examples/models/single/braindit.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/braindit.py`).

## Run

```bash
obrian run braindit -i recording.npy -m fmri
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
