# BrainPro — EEG

BrainPro (Ding et al., NeurIPS 2026, arXiv:2509.22050): process-conditioned EEG foundation model combining temporal encoding with spatial filters retrieved by channel/region identity. Four encoders — one shared plus three process-specific (affective/motor/other) — trained with masked reconstruction and a representation-separation loss on nine benchmarks. OBrian exposes the shared encoder's contextual tokens (64-d, mean-pooled per 5-s window). Non-commercial CBCR license.

Weights: https://huggingface.co/dycs/BrainPro-V1 — fetched by `obrian pull brainpro`.

## Install

```bash
uv tool install 'obrian[hf,models]'
obrian pull brainpro
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **19 channels**.
- Runnable example: `examples/models/single/brainpro.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/brainpro.py`).

## Run

```bash
obrian run brainpro -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
