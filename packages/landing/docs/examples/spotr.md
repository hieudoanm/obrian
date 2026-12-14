# SPOTR — EEG

SPOTR (IJCAI 2026): Spatio-temporal Pooling One-Token Reconstruction — a universal self-supervised framework for physiological signals pretrained on 20 datasets (>17M samples, >450k subjects) spanning EEG, iEEG, ECG and PPG. EEG/iEEG only here; SPOTR-Base checkpoint: 62.5M params, 512-d CLS embeddings.

Weights: https://huggingface.co/5gyyyyy/SPOTR — fetched by `obrian pull spotr`.

## Install

```bash
uv tool install 'obrian[hf,models,spotr]'
obrian pull spotr
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **20 channels**.
- Example sampling rate **200 Hz**.
- Runnable example: `examples/models/single/spotr.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/spotr.py`).

## Run

```bash
obrian run spotr -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
