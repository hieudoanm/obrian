# Brain-OF Large — EEG

Brain-OF Large (Guo et al., NeurIPS 2026): omnifunctional foundation model jointly pretrained on fMRI, EEG and MEG. Any-resolution ARNESS sampler — no fixed channel count. Large checkpoint: 331M params (150M active), 512-d embeddings.

Weights: https://huggingface.co/han-ning/Brain-OF-Large — fetched by `obrian pull brainof-large`.

## Install

```bash
uv tool install 'obrian[hf,models,brainof]'
obrian pull brainof-large
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **20 channels**.
- Example sampling rate **250 Hz**.
- Runnable example: `examples/models/single/brainof/brainof-large.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/brainof/brainof-large.py`).

## Run

```bash
obrian run brainof-large -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
