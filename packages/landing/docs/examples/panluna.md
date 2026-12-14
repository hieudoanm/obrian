# PanLUNA — EEG

PanLUNA (Zelic et al. 2026, arXiv:2604.04297): query-unified multimodal biosignal model pretrained on ~40k hours of EEG/ECG/PPG with masked-patch reconstruction. Learned queries cross-attend channel-wise patch features (temporal conv + FFT magnitude/phase embeddings + NeRF-style electrode positional encodings + sensor-type embeddings) into a fixed latent refined by a RoPE transformer. EEG only here — 5.4M params, 256-d patch latents, 256 Hz, 5-s windows.

Weights: https://huggingface.co/PulpBio/PanLUNA — fetched by `obrian pull panluna`.

## Install

```bash
uv tool install 'obrian[hf,models,panluna]'
obrian pull panluna
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **20 channels**.
- Example sampling rate **256 Hz**.
- Runnable example: `examples/models/single/panluna.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/panluna.py`).

## Run

```bash
obrian run panluna -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
