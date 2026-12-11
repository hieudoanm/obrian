# Signal-JEPA PreLocal — EEG

Signal-JEPA PreLocal is the locally-pretrained variant of Signal-JEPA: same 19-channel montage, 128 Hz, 2 s windows, 0.5-40 Hz band-pass + V->µV scaling, but only ~14k parameters (local pretraining, not the full JEPA objective).

Checkpoint: `braindecode/SignalJEPA-PreLocal-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull signaljepa-prelocal
```

## Input requirements

- Modality `eeg`; all 19 montage channels matched by name
- Resampled to 128 Hz automatically
- Minimum duration: **2 s**
- Scaling: volts -> microvolts; band-pass 0.5-40 Hz

## Run

```bash
obrian run signaljepa-prelocal -i recording.fif -m eeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [60, 64]    # 120 s recording -> 60 windows
```

## Gotchas

- Very small model — useful as a baseline, not a foundation encoder.
- See `signaljepa-pretrained` docs for the full variant.
