# Brant — iEEG

Brant (Yang et al.) is a large iEEG foundation model pretrained on ~1 TB of sEEG recordings. **16 channels, 250 Hz, 90 s windows, ~508M params** — the heaviest model in the runtime (~2 GB checkpoint).

Checkpoint: `braindecode/brant-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull brant        # ~2 GB — the biggest pull in the catalog
```

## Input requirements

- Modality `ieeg` (sEEG/ECoG)
- MNE file; channel names are patient-specific — positional model
- Exactly **16 channels** via `-c`
- Resampled to 250 Hz automatically
- Minimum duration: **90 s** per window — by far the longest requirement
- Scaling: per-channel p95 absolute

## Run

```bash
obrian run brant -i long_recording.edf -m ieeg \
  -c AD1,AD2,AD3,AD4,AH1,AH2,AH3,AH4,AM1,AM2,BG1,BG2,OF1,OF2,PO1,PO2
```

## Expected output

One 2048-d embedding per 90 s window:

```
encoded brant with ieeg
  device: mps
  shape:  [1, 2048]    # a 90 s clip -> exactly one window
  dtype:  float32
```

## Gotchas

- **90 s minimum is restrictive.** Most clinical iEEG files are long enough, but short epochs won't produce a single window — the adapter silently uses only complete windows (remainder dropped, noted in provenance).
- 508M params: expect noticeably slower loads and encodes than the other models; MPS helps on Apple Silicon.
- Pick channels that are actually simultaneous — Brant assumes a coherent 16-channel segment, not arbitrary electrodes.
