# Neuro-GPT — EEG

Neuro-GPT (Wang et al., ISBI 2024; arXiv:2311.03764): a self-supervised EEG foundation model pairing a braindecode-style EEGConformer encoder with a GPT decoder trained to reconstruct masked EEG chunks on TUH. This adapter exposes the frozen Conformer encoder only: fixed 22-channel montage (FP1..O2 incl. T1/T2/OZ), resampled to 250 Hz, per-channel z-scored, cut into 2-s chunks (500 samples, 0.2-s overlap) and encoded to 27 patch tokens of dim 40 per chunk. Returns a 40-d mean-pooled embedding plus per-token features. EEG only. Weights are GPL-3.0.

Weights: https://huggingface.co/wenhuic/Neuro-GPT — fetched by `obrian pull neuro-gpt`.

## Install

```bash
uv tool install 'obrian[hf,models,neuro-gpt]'
obrian pull neuro-gpt
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **22 channels**.
- Example sampling rate **250 Hz**.
- Runnable example: `examples/models/single/neuro-gpt.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/neuro-gpt.py`).

## Run

```bash
obrian run neuro-gpt -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
