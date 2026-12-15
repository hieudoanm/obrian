# MENDR — EEG

MENDR (NeurIPS 2026): Manifold-Embedded Neural Data Representations — a channel-agnostic EEG foundation model mapping any channel count to 32 virtual electrodes, 4 learnable frequency bands, windowed-covariance Log-Euclidean SPD tokens through a transformer (spatial path) plus a convolutional temporal path. Pretrained on the TUH EEG Corpus (30 epochs). EEG/iEEG, 200 Hz, 6 s epochs; 192-d feature embeddings.

Weights: https://huggingface.co/MatthewChen37/MENDR-Manifold-Embedded-Neural-Data-Representations — fetched by `obrian pull mendr`.

## Install

```bash
uv tool install 'obrian[hf,models,mendr]'
obrian pull mendr
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **20 channels**.
- Example sampling rate **200 Hz**.
- Runnable example: `examples/models/single/mendr.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/mendr.py`).

## Run

```bash
obrian run mendr -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
