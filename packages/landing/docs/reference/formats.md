`load_recording(path, modality=None)` infers the format from the file extension and returns a `BrainRecording`. Loaders extract metadata only — they never resample, filter or modify the data; model-specific preprocessing belongs to the adapter and is recorded in [provenance](/docs/reference/provenance/).

## Supported extensions

| Extensions | Backend | Requires |
| --- | --- | --- |
| `.npy`, `.npz` | NumPy loader | `[models]` extra (numpy) |
| `.fif`, `.edf`, `.bdf`, `.vhdr`, `.snirf`, `.nir`, `.hdr` | `mne.io.read_raw` (auto-detect) | `[models]` extra (mne) |

Anything else raises `ValidationError` listing the supported set. Missing deps raise `ValidationError` naming the extra to install.

## NumPy (.npy / .npz)

- Arrays must be **2D or 3D** — anything else is rejected.
- `.npz` archives load their first array member.
- Modality defaults to `eeg` unless overridden with `-m/--modality` or `modality=`.
- Channel names are synthetic (`ch0…chN`); sampling rate comes from an optional sidecar — a JSON file next to the array with the same name plus `.json` containing `{"sampling_rate": 250.0}`.

## MNE formats

- `read_raw(..., preload=False)` — headers/metadata only; the file path itself is handed to the adapter.
- Channel picks cover `meg`, `eeg`, `fnirs`, `seeg` (`ieeg`) and `ecog`.
- Modality is **guessed from channel types** when not overridden: fNIRS channels → `fnirs`; sEEG/ECoG/DBS → `ieeg`; MEG → `meg`; otherwise `eeg`.
- Units inferred per type: V (eeg/seeg/ecog), T (meg), M (fnirs).
- Metadata captured: `n_times`, `duration_s`, `sfreq`.

## BrainRecording

The object every adapter consumes:

```python
BrainRecording(
    data,               # ndarray (numpy) or Path (mne — adapter reads it)
    modality,           # eeg | meg | ieeg | fmri | fnirs
    sampling_rate,      # Hz or None
    channel_names,      # list[str]
    channel_types,      # list[str] (mne only)
    units,              # "V" | "T" | "M" | None
    source_path,        # Path
    source_format,      # "numpy" | "fif" | "edf" | ...
    metadata,           # dict — shape/dtype or n_times/duration_s
)
```

`validate_recording()` runs before every encode: rejects non-positive sampling rates and missing data.

## Channel selection

When a recording's channel count differs from what the checkpoint expects, pass names explicitly — selection is never automatic:

```bash
obrian run biot-six-datasets -i rec.fif -m eeg -c Fp1,Fp2,Fpz

# or via the SDK
handle.encode(recording, channels=["Fp1", "Fp2", "Fpz"])
```

Unknown channel names raise `ValidationError`. See [errors](/docs/reference/errors/) for the full validation surface.
