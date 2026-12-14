# SPERA-Base — EEG

SPERA (Kim et al., NeurIPS 2026): a JEPA EEG foundation model with a learnable Legendre-polynomial spherical prior over electrode geometry. Accepts any EEG montage — electrode coordinates are resolved from channel names via the MNE standard_1005/colin27_1005 montage. Input is resampled to 200 Hz, per-channel z-scored and clipped to ±15 SD, cut into 1-s patches (max 4096 channel x patch tokens). Returns a 896-d mean-pooled embedding plus per-token features. EEG only.

Weights: https://huggingface.co/sees4321/SPERA_EEG — fetched by `obrian pull spera-eeg`.

## Install

```bash
uv tool install 'obrian[hf,models,spera-eeg]'
obrian pull spera-eeg
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **19 channels**.
- Example sampling rate **200 Hz**.
- Runnable example: `examples/models/single/spera-eeg.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/spera-eeg.py`).

## Run

```bash
obrian run spera-eeg -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
