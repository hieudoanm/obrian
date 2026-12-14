# EEG-X — EEG

EEG-X (Mohammadi Foumani et al. 2026, arXiv:2511.08861): device-agnostic, noise-robust EEG foundation model from Emotiv. OBrian exposes the released four-layer TUAB (TUH Abnormal) encoder for transfer learning — spectral tokenizer (one-sided FFT magnitudes of 128-sample patches) + 4-layer self-attention context encoder over channel x patch tokens. Headless checkpoint; 16-d mean-pooled token embedding per 10-s window. Weights under Emotiv research-and-academic-use terms.

Weights: https://github.com/Emotiv/EEG-X — fetched by `obrian pull eeg-x`.

## Install

```bash
uv tool install 'obrian[hf,models]'
obrian pull eeg-x
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **19 channels**.
- Runnable example: `examples/models/single/eeg-x.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/eeg-x.py`).

## Run

```bash
obrian run eeg-x -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
