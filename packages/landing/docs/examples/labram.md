# LaBraM — EEG

LaBraM (Jiang et al., NeurIPS 2024) is a vector-quantized EEG foundation model. **200 Hz, any subset of the canonical 10-10 montage (up to 128 channels), 15 s context**, ~5.8M params, MIT weights.

The differentiator: channel **names** are forwarded to the model, which picks the matching position embeddings — so any standard 10-10 subset works without retraining.

Checkpoint: `braindecode/labram-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull labram
```

## Input requirements

- Modality `eeg`; **MNE file required** — channel names must be real 10-10 labels (`.npy` arrays get synthetic `ch0…chN` names and will be rejected)
- Channels must be canonical 10-10 names (Fp1, C3, POz, …); non-canonical names raise an error inside the model
- Resampled to 200 Hz automatically
- Minimum duration: **15 s** (3000 samples at 200 Hz)
- Scaling: V → 100 µV units (×1e4)

## Run

```bash
obrian run labram -i oddball.fif -m eeg -c Fz,Cz,Pz,F3,C3,P3,F4,C4,P4,O1,Oz,O2
```

12 channels is fine — no need to pad to a fixed count.

## Expected output

One 200-d embedding per 15 s window:

```
encoded labram with eeg
  device: cpu
  shape:  [4, 200]     # 60 s recording -> 4 windows
  dtype:  float32
```

## Gotchas

- **This is the model to reach for when montages differ between recordings** — as long as names are 10-10, subsets just work.
- Weird channel names (`EEG 001`, `CH1`) will fail — rename channels in MNE first or use a positional model (BIOT/CBraMod/BENDR) instead.
- Minimum 15 s per window is longer than BIOT's 5 s; short epochs get dropped.
