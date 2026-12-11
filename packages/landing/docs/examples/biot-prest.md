# BIOT-PREST — EEG

BIOT-PREST is a Biosignal Transformer variant pretrained on the PREST resting-state EEG dataset. Same architecture and positional channel handling as the six-datasets BIOT checkpoint: **200 Hz, 5 s windows**, ~3.4M-class encoder, any **16** channels.

Checkpoint: `braindecode/biot-pretrained-prest-16chs`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull biot-prest
```

## Input requirements

- Modality `eeg`; **any 16 channels** — pass `channels=[...]` to select a subset, or supply a 16-channel recording
- Resampled to 200 Hz automatically
- Minimum duration: **5 s** (1000 samples at 200 Hz)
- Scale: per-channel p95 absolute

## Run

```bash
obrian run biot-prest -i recording.fif -m eeg --channels Fp1,Fp2,F7,F3,Fz,F4,F8,FT9,FC5,FC1,FC2,FC6,FT10,T7,C3,Cz
```

## Expected output

One 256-d embedding per 5 s window (verified on MPS):

```
shape:  [24, 256]    # 120 s recording -> 24 windows
```

## Gotchas

- Channel count is enforced by the checkpoint (16) — unlike channel-independent models, BIOT variants are positional.
- Pretrained on resting-state EEG; embeddings transfer best to resting-state/sleep downstream tasks.
