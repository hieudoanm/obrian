`load_recording(path, modality=None)` infers the format from the file extension and returns a `BrainRecording`. Loaders extract metadata only — they never resample, filter or modify the data; model-specific preprocessing belongs to the adapter and is recorded in [provenance](/docs/reference/provenance/).

## Supported extensions

| Extensions | Backend | Requires |
| --- | --- | --- |
| `.npy`, `.npz` | NumPy loader | `[models]` extra (numpy) |
| `.fif`, `.edf`, `.bdf`, `.vhdr`, `.snirf`, `.nir`, `.hdr` | `mne.io.read_raw` (auto-detect) | `[models]` extra (mne) |
| `.set` | EEGLAB — same MNE dispatch | `[models]` extra (mne) |
| `.ds` (CTF directory), `.sqd`, `.con` (KIT) | MEG — same MNE dispatch | `[models]` extra (mne) |
| `.cnt` (Neuroscan/ANT), `.mff` (EGI), `.lay` (Persyst), `.gdf` | same MNE dispatch | `[models]` extra (mne) |
| `.nii`, `.nii.gz` | nibabel — 3-D/4-D volumes | `[nifti]` extra |
| `.dtseries.nii` | nibabel — CIFTI-2 dense time series | `[nifti]` extra |
| `.ptseries.nii` | nibabel — CIFTI-2 parcellated series | `[nifti]` extra |
| `.func.gii` | nibabel — GIFTI surface data series | `[nifti]` extra |
| `.xdf`, `.xdf.gz` | pyxdf — Lab Streaming Layer | `[xdf]` extra |
| `.ns1`–`.ns6`, `.nev` (Blackrock), `.plx` (Plexon), `.ncs` (Neuralynx) | python-neo | `[neo]` extra |
| `.nwb` | pynwb — Neurodata Without Borders | `[nwb]` extra |

Anything else raises `ValidationError` listing the supported set. GIFTI geometry/label files (`.surf.gii`/`.label.gii`), FreeSurfer volumes (`.mgz`) and CIFTI dense scalars/labels (`.dscalar.nii`/`.dlabel.nii`) are recognised but rejected with an explanation. Missing deps raise `ValidationError` naming the extra to install.

## NumPy (.npy / .npz)

- Arrays must be **2D, 3D or 4D** — anything else is rejected.
- `.npz` archives load their first array member.
- Modality defaults to `eeg` unless overridden with `-m/--modality` or `modality=`.
- Channel names are synthetic (`ch0…chN`); sampling rate comes from an optional sidecar — a JSON file next to the array with the same name plus `.json` containing `{"sampling_rate": 250.0}`.

## MNE formats

- `read_raw(..., preload=False)` — headers/metadata only; the file path itself is handed to the adapter.
- Channel picks cover `meg`, `eeg`, `fnirs`, `seeg` (`ieeg`) and `ecog`.
- Modality is **guessed from channel types** when not overridden: fNIRS channels → `fnirs`; sEEG/ECoG/DBS → `ieeg`; MEG → `meg`; otherwise `eeg`.
- Units inferred per type: V (eeg/seeg/ecog), T (meg), M (fnirs).
- Metadata captured: `n_times`, `duration_s`, `sfreq`.

## NIfTI volumes (.nii / .nii.gz)

- 4-D volumes load as voxel-space fMRI recordings `(X, Y, Z, T)`; 3-D single volumes get a singleton time axis.
- The scanner **affine** and **TR** (from the header zooms) are preserved in metadata — adapters and the parcellation engine rely on them.
- Modality is `fmri`; overriding to anything else is rejected.
- Voxel-clip models (NeuroSTORM, Omni-fMRI, TABLeT) consume these directly; parcellated-series models need the parcellation step below.

## CIFTI dense series (.dtseries.nii)

- The data matrix `(T, n_grayordinates)` is transposed to `(n_grayordinates, T)` — matching the channel-first contract of every other format.
- TR is read from the series axis (converted ms → s) and the brain-structure breakdown (cortex left/right plus subcortical structures) is recorded in metadata.
- Universal Brain's upstream processor consumes CIFTI natively.

## CIFTI parcellated series (.ptseries.nii)

- The format HCP distributes parcellated time series in — exactly what the ROI-series fMRI models (BrainLM, CortexMAE family) consume.
- The matrix `(T, parcels)` transposes to `(parcels, T)`; parcel names become channel names and TR comes from the series axis.
- Modality is `fmri`; anything else is rejected.

## GIFTI surface series (.func.gii)

- One data array per timepoint over surface vertices — stacks to `(vertices, T)` with vertex indices as channel names.
- GIFTI carries no standardised TR, so `sampling_rate` stays None rather than being guessed.
- Geometry meshes (pointset/triangle intents) and label atlases are rejected with explanations — neither is a recording; single-frame statistical maps are outside ingestion.
- Modality is `fmri`; anything else is rejected.

## XDF / Lab Streaming Layer (.xdf, .xdf.gz)

- XDF multiplexes streams; ingestion requires **exactly one physiological stream** (typed EEG/MEG/iEEG/fNIRS) — multiple are refused with a listing, never merged.
- Marker streams become event annotations.
- LSL timestamps are often jittered: the loader never interpolates — it reports the effective rate and maximum jitter in metadata instead.
- Channel labels/units come from the stream `desc` when present.

## Acquisition formats via python-neo (.ns1–.ns6/.nev/.plx/.ncs)

- How clinical and animal electrophysiology actually exists: Blackrock continuous files, Plexon `.plx`, Neuralynx directories (pass any `.ncs` file — the whole directory is read).
- Exactly **one segment** and **one analog signal** are required — multi-segment recordings and multi-stream files are refused, never concatenated or merged.
- Data rescale honestly to volts; the native unit is kept in metadata.
- These formats carry no channel-type metadata, so modality defaults to `ieeg` and overrides pass through.

## NWB (.nwb)

- Exactly **one ElectricalSeries** in acquisition is required — multiple are refused by name.
- Data transpose to `(channels, samples)` with conversion factors applied; electrode-table labels become channel names.
- Irregular-timestamp series report their jitter instead of pretending a uniform rate.

## Parcellation (the `[parcellate]` extra)

Voxel volumes become atlas ROI series — the input contract of most fMRI foundation models — via nilearn's `NiftiLabelsMasker` (mean signal per label, resampling when atlas and volume grids disagree):

```bash
obrian run cortexmae -i bold.nii.gz --parcellate schaefer400
```

```python
from obrian.data.parcellate import parcellate_recording
roi_rec = parcellate_recording(recording, "schaefer400")
```

Fetchable schemes: `schaefer100` (BrainMass/BrainGFM), `schaefer400` (CortexMAE/BrainHarmony), `schaefer1000`. Atlases are fetched once by nilearn into `~/nilearn_data` — nothing is bundled. Schemes volumetric relabelling cannot honestly produce are rejected with an explanation: BrainLM's A424 (label map not published in fetchable form), the Schaefer+Tian 450-ROI fusion, and Gordon-333 (surface parcellation). The parcellation is recorded in [provenance](/docs/reference/provenance/) `metadata["operations"]`.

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
