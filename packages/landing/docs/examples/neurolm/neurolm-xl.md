# NeuroLM-XL — EEG

NeuroLM-XL (Jiang et al., ICLR 2025): a multimodal EEG+language foundation model that treats EEG as a foreign language. This adapter exposes the frozen neural tokenizer only — a 12-layer transformer (n_embd=768) that embeds 1-s (200-sample @200 Hz) channel segments into 768-d tokens using channel identity and time embeddings over upstream's standard_1020 electrode list. Input is converted to microvolts, band-passed 0.1-75 Hz, notch-filtered at 50/60 Hz and resampled to 200 Hz; each (channel, second) pair is one token row (max 1024 rows per forward, longer signals are chunked). Returns per-token EEG embeddings plus a mean-pooled embedding. EEG only.

Weights: https://huggingface.co/Weibang/NeuroLM — fetched by `obrian pull neurolm-xl`.

## Install

```bash
uv tool install 'obrian[hf,models,neurolm]'
obrian pull neurolm-xl
```

## Input requirements

- MNE file or `.npy`/array input.
- Example input uses **19 channels**.
- Example sampling rate **200 Hz**.
- Runnable example: `examples/models/single/neurolm/neurolm-xl.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/neurolm/neurolm-xl.py`).

## Run

```bash
obrian run neurolm-xl -i recording.fif -m eeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
