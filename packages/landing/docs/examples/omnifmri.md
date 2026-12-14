# Omni-fMRI — fMRI

Omni-fMRI (OneMore1, ICML 2026) atlas-free fMRI foundation model: an adaptive-patch 3-D Vision Transformer MAE over (40, 96, 96, 96) inputs where the 40 channels are consecutive fMRI frames. OBrian exposes the encoder CLS token (768-d) per 40-frame clip, following the upstream extract_feat.py protocol (importance-guided adaptive patching, method='std', thresholds=[0.23], num_scales=2). Input is a (96, 96, 96, T) volume; consecutive non-overlapping 40-frame clips, short tails zero-padded. fMRI volumes only — parcellated ROI series are not valid input.

Weights: https://huggingface.co/OneMore1/Omni-fMRI — fetched by `obrian pull omnifmri`.

## Install

```bash
uv tool install 'obrian[hf,models,omnifmri]'
obrian pull omnifmri
```

## Input requirements

- Parcellated fMRI time series (`.npy`) or 4-D volume via `from_array`.
- Example input uses **96 channels**.
- Runnable example: `examples/models/single/omnifmri.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/omnifmri.py`).

## Run

```bash
obrian run omnifmri -i recording.npy -m fmri
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
