# EEG-VJEPA ViT-B — EEG

EEG-VJEPA ViT-Base (Hojjati et al., arXiv:2507.03633): the larger sibling of eeg-vjepa-vit-m — ViT-Base backbone (d=768, L=12, NH=12, 85M params) with patch (4, 30), tubelet 2 and num_frames=16 (512 tokens). Input must be exactly the 19-channel 10-20 subset, resampled to 100 Hz, 1-40 Hz band-passed and channel-wise z-scored; the adapter forms overlapping 5-s windows (2.5-s hop) and groups them into 16-frame samples (~80 s per sample). Returns a 768-d mean-pooled embedding plus per-token features. EEG only.

Weights: https://huggingface.co/amir-hlp/EEG-VJEPA — fetched by `obrian pull eeg-vjepa-vit-b`.

## Install

```bash
uv tool install 'obrian[hf,models,eeg-vjepa]'
obrian pull eeg-vjepa-vit-b
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **19 channels**.
- Example sampling rate **250 Hz**.
- Runnable example: `examples/models/single/eegvjepa/eeg-vjepa-vit-b.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/eegvjepa/eeg-vjepa-vit-b.py`).

## Run

```bash
obrian run eeg-vjepa-vit-b -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
