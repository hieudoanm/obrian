# MEG-GPT — MEG

MEG-GPT (Huang et al., Imaging Neuroscience 2026): a data-driven tokenizer (EphysTokenizer) plus a causal time-attention GPT pretrained on source-space MEG. Input is parcellated source-space timeseries — up to 52 Glasser parcels in the released order at 250 Hz, z-scored per parcel (sign-flip alignment is an upstream step not reproduced by the braindecode port). Returns per-parcel 256-d features mean-pooled over 30 s chunks. MEG only; expects precomputed parcel timeseries, not sensor-level data.

Weights: https://huggingface.co/braindecode/meggpt-pretrained — fetched by `obrian pull meggpt`.

## Install

```bash
uv tool install 'obrian[hf,models]'
obrian pull meggpt
```

## Input requirements

- MNE file (`.fif`) or array input.
- Example input uses **52 channels**.
- Example sampling rate **250 Hz**.
- Runnable example: `examples/models/single/meggpt.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/meggpt.py`).

## Run

```bash
obrian run meggpt -i recording.fif -m meg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
