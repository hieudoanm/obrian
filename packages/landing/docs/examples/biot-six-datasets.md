# BIOT Six-Datasets — EEG

BIOT (Braindecode port of Yang et al. 2023, arXiv:2305.10351) is a compact EEG transformer pretrained on six datasets. **18 channels, 200 Hz, 5 s windows**, ~3.4M params, MIT weights.

Checkpoint: `braindecode/biot-pretrained-six-datasets-18chs` (~28 MB).

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull biot-six-datasets
```

## Input requirements

- Modality `eeg`, MNE file (`.fif`, `.edf`, `.bdf`, `.vhdr`) or `.npy`
- Exactly **18 channels** after selection — pick them with `-c`
- Any sampling rate: the adapter resamples to 200 Hz automatically
- Minimum duration: **5 s** per window; a 30 s recording → 6 windows
- Scaling: per-channel p95 absolute (recorded in provenance)

## Run

```bash
obrian run biot-six-datasets -i recording.fif -m eeg \
  -c Fp1,Fp2,Fpz,F3,Fz,F4,C3,Cz,C4,P3,Pz,P4,O1,Oz,O2,F7,F8,T7,T8
```

Or in Python:

```python
from obrian import BrainRuntime
from obrian.data.formats import load_recording

runtime = BrainRuntime()
runtime.pull("biot-six-datasets")                      # or: obrian pull biot-six-datasets
handle = runtime.load("biot-six-datasets", device="auto")
rec = load_recording("recording.fif", modality="eeg")
result = handle.encode(rec, channels=["Fp1", "Fp2", "...", "T8"])
```

## Expected output

One embedding vector per 5 s window, 256-d:

```
encoded biot-six-datasets with eeg
  device: mps
  shape:  [6, 256]     # 30 s recording -> 6 windows
  dtype:  float32
```

`result["provenance"]` records the resample target, window size, scaling and channel list — check it if numbers look off.

## Gotchas

- Channel names must match the file **exactly** (case-sensitive). List them first: `python -c "import mne; r=mne.io.read_raw_fif('recording.fif'); print(r.ch_names)"`
- Fewer than 18 selected channels or a typo → `ValidationError` naming the missing/extra channels.
- Short recordings are not padded — under 5 s raises an error.
