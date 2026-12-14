# EEG-VJEPA ViT-M — EEG

EEG-VJEPA ViT-Medium (Hojjati et al., arXiv:2507.03633): a joint-embedding predictive EEG foundation model treating EEG as video — 19 channels x 500 samples (5 s @ 100 Hz) frames stacked num_frames=32 deep. Backbone is a ViT with patch (4, 30) and tubelet 4 over the frame axis (512 tokens, d=384, 21M params). Input must be exactly the 19-channel 10-20 subset, resampled to 100 Hz, 1-40 Hz band-passed and channel-wise z-scored; the adapter forms overlapping 5-s windows (2.5-s hop) and groups them into 32-frame samples (~160 s per sample). Returns a 384-d mean-pooled embedding plus per-token features. EEG only.

Weights: https://huggingface.co/amir-hlp/EEG-VJEPA — fetched by `obrian pull eeg-vjepa-vit-m`.

## Install

```bash
uv tool install 'obrian[hf,models,eeg-vjepa]'
obrian pull eeg-vjepa-vit-m
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **19 channels**.
- Example sampling rate **250 Hz**.
- Runnable example: `examples/models/single/eegvjepa/eeg-vjepa-vit-m.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/eegvjepa/eeg-vjepa-vit-m.py`).

## Run

```bash
obrian run eeg-vjepa-vit-m -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
