# PopT (PopulationTransformer) — iEEG

PopT (Chau et al., 2024): a self-supervised population model for intracranial recordings (sEEG/iEEG). It does not encode raw signals — each electrode is represented by a frozen per-channel foundation-model feature (here the released BrainBERT STFT embedding, 768-d) and a Transformer aggregates across the electrode population with spatial position encodings from integer coordinates. This adapter runs the two-stage pipeline: per-electrode BrainBERT features at 2048 Hz over 1 s windows, then PopT, mean-pooled over windows. iEEG only. Electrode coordinates come from the recording; MNE head-frame positions are converted to relative-mm integer indices — a documented deviation from the upstream Brain Treebank coordinate space.

Weights: https://huggingface.co/braindecode/popt-pretrained — fetched by `obrian pull popt`.

## Install

```bash
uv tool install 'obrian[hf,models]'
obrian pull popt
```

## Input requirements

- MNE file or array input.
- Example input uses **20 channels**.
- Example sampling rate **2048 Hz**.
- Runnable example: `examples/models/single/popt.py` (`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N] uv run python single/popt.py`).

## Run

```bash
obrian run popt -i recording.fif -m ieeg
```

## Expected output

Frozen embeddings under `output["embeddings"]` — one vector per window/epoch. Run the example script for the exact shape and device on your hardware.

## Gotchas

- Input specs above come from the verified example script; other declared modalities (if any) are implemented but not hardware-verified.
