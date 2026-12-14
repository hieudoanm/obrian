# S-CEReBrO — EEG

S-CEReBrO (PulpBio): the most compact foundation model in the registry (2.4M params) — a self-supervised masked-autoencoding EEG encoder with windowed alternating spatial/temporal attention, pretrained on TUEG plus sixteen corpora at 200 Hz. The encoder is channel-count-dependent at construction but all weights are channel-independent, so the adapter rebuilds the lightweight backbone per distinct montage with strict weight loads. Weights are CC BY-ND — usable unmodified for inference.

Weights: https://huggingface.co/PulpBio/S-CEReBrO — fetched by `obrian pull scerebro`.

## Install

```bash
uv tool install 'obrian[hf,models,scerebro]'
obrian pull scerebro
```

## Input requirements

- EEG at **200 Hz**, up to **64 channels**, any montage (positions derived from channel names; unknown names fall back to origin exactly as upstream packing did).
- Upstream-faithful preprocessing adapter-side: notch 60 Hz, bandpass 0.3–75 Hz, µV conversion, per-channel min-max scaling per window — all recorded in provenance.
- Non-overlapping windows up to 30 s (the pretraining slice length); trailing partial windows still encode for the mean embedding.
- Runnable example: `examples/models/single/scerebro.py`.

## Run

```bash
obrian run scerebro -i recording.fif -m eeg
```

## Expected output

Mean-pooled 180-d embedding per window — the pooling upstream fine-tuning uses. Token counts per window are reported in provenance.

## Gotchas

- Window-token `latents` are only returned when all windows are uniform-length; a trailing partial window is still included in the mean embedding.
- Very short recordings (< 1 s patches) are rejected — patch size is fixed at one second.
