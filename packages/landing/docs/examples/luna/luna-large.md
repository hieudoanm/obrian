# LUNA-Large — EEG

Latent Unified Network Architecture (Döner et al., NeurIPS 2025, arXiv:2510.22257): topology-agnostic EEG model — learned queries cross-attend channel-wise patch features into a fixed latent, so compute scales linearly with channel count. Pretrained on >21,000 h of TUEG + Siena. EEG only, 256 Hz. Large checkpoint ~43M params.

Weights: https://huggingface.co/PulpBio/LUNA — fetched by `obrian pull luna-large`.

## Install

```bash
uv tool install 'obrian[hf,models]'
obrian pull luna-large
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **34 channels**.
- Example sampling rate **250 Hz**.
- Runnable example: `examples/models/single/luna/luna-large.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/luna/luna-large.py`).

## Run

```bash
obrian run luna-large -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
