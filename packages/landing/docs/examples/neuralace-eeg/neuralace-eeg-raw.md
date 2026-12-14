# Neuralace EEG Encoder 41ch-120Hz — EEG

Neuralace EEG Encoder (114M params): a HuBERT-style EEG foundation model that reads any scalp montage through a frozen SEANet+RVQ codec onto 41 predefined sites. The vendored upstream feature extractor performs notch 50/60 Hz, 0.1-75 Hz band-pass, resampling to 120 Hz and name/position-based site mapping (missing sites zeroed). Input must be microvolts; OBrian volt recordings are converted. Returns 768-d frame embeddings (30 fps) mean-pooled per recording. EEG only.

Weights: https://huggingface.co/Neuralace-AI/eeg-encoder-41ch-120hz — fetched by `obrian pull neuralace-eeg-raw`.

## Install

```bash
uv tool install 'obrian[hf,models,neuralace-eeg]'
obrian pull neuralace-eeg-raw
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **19 channels**.
- Example sampling rate **256 Hz**.
- Runnable example: `examples/models/single/neuralace-eeg/neuralace-eeg-raw.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/neuralace-eeg/neuralace-eeg-raw.py`).

## Run

```bash
obrian run neuralace-eeg-raw -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
