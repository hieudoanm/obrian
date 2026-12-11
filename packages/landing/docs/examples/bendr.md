# BENDR — EEG

BENDR (Kostas, Aros & Christodoulou, ICLR 2021) is the classic self-supervised EEG encoder — a convolutional front-end over raw waveform. **20 channels, 250 Hz, 4 s windows**, MIT weights.

Checkpoint: `braindecode/braindecode-bendr` (~628 MB — the largest of the EEG family).

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull bendr
```

## Input requirements

- Modality `eeg`; MNE file or `.npy`
- Exactly **20 channels**
- Resampled to 250 Hz automatically
- Minimum duration: **4 s** per window (1000 samples)
- Scaling: per-channel min-max to [-1, 1] (OpenEEGBench eval norm)

## Run

```bash
obrian run bendr -i task_eeg.fif -m eeg \
  -c Fp1,Fp2,Fpz,F3,Fz,F4,F7,F8,C3,Cz,C4,P3,Pz,P4,O1,Oz,O2
```

## Expected output

One 512-d embedding per 4 s window:

```
encoded bendr with eeg
  device: mps
  shape:  [15, 512]    # 60 s recording -> 15 windows
  dtype:  float32
```

## Gotchas

- The 628 MB checkpoint makes `obrian pull bendr` noticeably slower than the other EEG models.
- Min-max scaling is sensitive to artefacts — a single huge spike compresses the whole window. If embeddings look degenerate, check the recording for flat/dead channels first.
- Like all positional-channel models, `-c` selects names but the model doesn't know 10-10 positions — order matters less than count here, but keep a consistent order across recordings.
