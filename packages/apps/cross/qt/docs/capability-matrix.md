# OBrian Desktop — capability matrix

Statuses: **Full** = verified end-to-end · **Limited** = works with documented
restrictions · **Experimental** = partial/unverified paths · **No** =
unsupported.

"Model inference" is per-model/adapter — file-format support never implies it.

| Modality | Import                                                                                             | Inspect                                                                                      | Visualise                                                                          | Preprocess                                                               | Export                                                                        | Model inference                                                            |
| -------- | -------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| EEG      | Full (`.npy/.npz/.fif/.edf/.bdf/.vhdr/.snirf/.nir/.hdr`)                                           | Full                                                                                         | Full (signal + topography + cortical surface)                                      | Full (array ops; chunked filtering >256 MiB segments)                    | Full (`.npy`+sidecar, `.fif` for MNE-native, BIDS-EEG tree via Detail → BIDS) | Per adapter — e.g. EEG adapters verified per manifest `verification` flags |
| MEG      | Full (`.fif` CTF/Neuromag)                                                                         | Limited — channel positions extracted from FIF/CTF headers; comp-matrix details not expanded | Limited — sensor layout + MEG topomap (grad/mag); cortical surface is EEG-oriented | Limited — temporal ops OK; spatial ops absent; average reference refused | Limited (`.npy`+sidecar carries positions where source exposes them)          | Per adapter (MEGXL/BBL/MEG-GPT declared; hardware-verified subset only)    |
| OPM-MEG  | Experimental — loads only if the file parses as FIF/MNE; no OPM-specific geometry handling         | Limited                                                                                      | Limited                                                                            | Limited                                                                  | Limited                                                                       | No verified adapter path                                                   |
| iEEG     | Full (`.fif`/EDF SEEG/ECoG)                                                                        | Full                                                                                         | Full (signal + seeg/ecog topomap where positioned)                                 | Full                                                                     | Full (`.fif`/EDF MNE-native, BIDS-iEEG tree)                                  | Per adapter (several iEEG-verified adapters exist)                         |
| fMRI     | No — NIfTI volumes rejected by `BrainRecording` (explicit error); slice browsing works in Datasets | Limited (volume proxy metadata)                                                              | Limited (orthogonal slice planes + timepoints)                                     | No                                                                       | No                                                                            | Parcellated `.npy` inputs only (per-model parcel count)                    |
| fNIRS    | Full (`.snirf` via MNE)                                                                            | Full                                                                                         | Limited                                                                            | Limited                                                                  | Full (`.snirf` when probe geometry present, else `.npy`+sidecar)              | Per adapter (SNIRF→MNE path)                                               |

## Notes

- Average reference applies to EEG-eligible channel types (eeg/seeg/ecog),
  excludes marked-bad and auxiliary channels, and is refused for MEG.
- NIfTI/CIFTI model ingestion is not implemented; fMRI adapters consume
  parcellated time series (`.npy`/`.npz`), not volumes.
- `.npz`/`.npy`+sidecar is the derivative format for non-MNE-native sources;
  `format_limitations` is recorded in every sidecar.
- File annotations (MNE events/markers) are captured into recording metadata,
  re-timed by resample/crop transforms (clipped to the kept window), and carried
  in derivative sidecars and SNIRF stim groups. User annotations in app state
  remain tied to the source recording.
- `.snirf` derivatives require `S#_D# <wavelength>` channel names plus 12-float
  positions (source/detector/midpoint geometry + wavelength); fNIRS recordings
  lacking them stay on `.npy`+sidecar.
- BIDS-derivative export (Detail → BIDS…) writes a dataset tree for
  eeg/ieeg/seeg/ecog/meg: `.edf` (eeg/ieeg) or `.fif` (meg) +
  channels/events/electrodes/coordsystem sidecars. It requires a `sub-` entity —
  parsed from the source filename or supplied explicitly; fNIRS/fMRI are not
  exported (BIDS-fNIRS expects concentration data, BIDS-fMRI expects NIfTI
  volumes).
- Filtering chunks `sosfiltfilt` into ~256 MiB segments with an overlap of
  `clamp(20/f_min, 1, 120)` s — validated equivalent to the global call to
  ~1e-12 (float64 roundoff) in `test_scientific_ops.py`.
