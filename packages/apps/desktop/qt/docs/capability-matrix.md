# OBrian Desktop — capability matrix

Statuses: **Full** = verified end-to-end · **Limited** = works with documented restrictions · **Experimental** = partial/unverified paths · **No** = unsupported.

"Model inference" is per-model/adapter — file-format support never implies it.

| Modality | Import | Inspect | Visualise | Preprocess | Export | Model inference |
| --- | --- | --- | --- | --- | --- | --- |
| EEG | Full (`.npy/.npz/.fif/.edf/.bdf/.vhdr/.snirf/.nir/.hdr`) | Full | Full (signal + topography) | Full (array ops) | Full (`.npy`+sidecar, `.fif` for MNE-native) | Per adapter — e.g. EEG adapters verified per manifest `verification` flags |
| MEG | Full (`.fif` CTF/Neuromag) | Limited — sensor _kinds_ recorded; per-coil positions not extracted from FIF | Limited — position-dependent views need metadata the reader does not yet provide | Limited — temporal ops OK; spatial ops absent; average reference refused | Limited (`.npy`+sidecar; spatial metadata carried only where source exposes it) | Per adapter (MEGXL/BBL/MEG-GPT declared; hardware-verified subset only) |
| OPM-MEG | Experimental — loads only if the file parses as FIF/MNE; no OPM-specific geometry handling | Limited | Limited | Limited | Limited | No verified adapter path |
| iEEG | Full (`.fif` SEEG/ECoG channel types) | Full | Full | Full | Full (`.fif` for MNE-native) | Per adapter (several iEEG-verified adapters exist) |
| fMRI | No — NIfTI volumes rejected by `BrainRecording` (explicit error); slice browsing works in Datasets | Limited (volume proxy metadata) | Limited (orthogonal slice planes + timepoints) | No | No | Parcellated `.npy` inputs only (per-model parcel count) |
| fNIRS | Full (`.snirf` via MNE) | Full | Limited | Limited | Limited (`.npy`+sidecar) | Per adapter (SNIRF→MNE path) |

## Notes

- Average reference applies to EEG-eligible channel types (eeg/seeg/ecog), excludes marked-bad and auxiliary channels, and is refused for MEG.
- NIfTI/CIFTI model ingestion is not implemented; fMRI adapters consume parcellated time series (`.npy`/`.npz`), not volumes.
- `.npz`/`.npy`+sidecar is the derivative format for non-MNE-native sources; `format_limitations` is recorded in every sidecar.
