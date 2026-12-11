# Signal-JEPA Pretrained — EEG

Signal-JEPA (S-JEPA) is a joint-embedding EEG foundation model (~3.5M params). **128 Hz, fixed 19-channel montage** (Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, Fz, Cz, Pz), **2 s windows**; 0.5-40 Hz band-pass + V->µV scaling per the model docs.

Checkpoint: `braindecode/SignalJEPA-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull signaljepa-pretrained
```

## Input requirements

- Modality `eeg`; all 19 montage channels matched by name (reordered automatically; missing channels rejected)
- Resampled to 128 Hz automatically
- Minimum duration: **2 s** (256 samples at 128 Hz)
- Scaling: volts -> microvolts; band-pass 0.5-40 Hz

## Run

```bash
obrian run signaljepa-pretrained -i recording.fif -m eeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [60, 64]    # 120 s recording -> 60 windows
```

## Gotchas

- The 19-channel montage is fixed — this is not an any-channel model.
- `signaljepa-prelocal` is the same architecture with locally-pretrained weights (tiny head, 14k params).
