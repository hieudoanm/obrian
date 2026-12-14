# Neuralace EEG Codec — EEG

Neuralace EEG Codec 41ch-120Hz (Neuralace-AI, CC BY-NC 4.0): causal SEANet + transformer neural codec with a 16-level residual vector quantizer for 41-site scalp EEG at 120 Hz. Turns (41, T) microvolts into discrete codes (16 x 1024 entries, 30 fps, 0.3-4.8 kbps) plus the continuous 256-d pre-quantizer latent. 9.4M parameters; designed as the input layer of the Neuralace EEG encoder.

Weights: https://huggingface.co/Neuralace-AI/eeg-codec-41ch-120hz — fetched by `obrian pull neuralace-codec`.

## Install

```bash
uv tool install 'obrian[hf,models,neuralace-eeg]'
obrian pull neuralace-codec
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **19 channels**.
- Example sampling rate **256 Hz**.
- Runnable example: `examples/models/single/neuralace-eeg/neuralace-codec.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/neuralace-eeg/neuralace-codec.py`).

## Run

```bash
obrian run neuralace-codec -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
