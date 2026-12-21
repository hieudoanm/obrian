# 03 — User stories

## US-1 — Researcher: run a foundation model on my EEG recording

**As** a neuroscience researcher, **I want** to encode a `.fif`/`.edf` recording with a published foundation model **so that** I get embeddings without assembling the model's dependencies myself.

Acceptance:

- `obrian pull biot-six-datasets` downloads `braindecode/biot-pretrained-six-datasets-18chs` and records SHA-256 hashes.
- `obrian run biot-six-datasets -i rec.fif -m eeg -c FP1,FP2,...` produces embeddings + provenance; mismatched channel sets fail with a clear `ValidationError`, never silent resampling of channel identity.

## US-2 — Engineer: batch-embed a dataset

**As** an ML engineer, **I want** a stable programmatic interface **so that** I can loop over recordings in Python.

Acceptance:

- `BrainRuntime().load("biot-six-datasets")` then `handle.encode(rec)` per file; `runtime.unload()` frees weights.
- Errors are typed (`ModelNotInstalledError`, `ValidationError`, `DeviceError`, …) so callers can branch on them.

## US-3 — App developer: serve models to a frontend

**As** an application developer, **I want** a localhost REST API **so that** a web UI or pipeline can trigger inference.

Acceptance:

- `obrian serve` binds 127.0.0.1:11435 only; `/api/health` reports loaded models; `/api/encode` returns `request_id`, output shape/dtype, provenance and `duration_seconds` — never raw tensor payloads.

## US-4 — Custodian: reproduce a result later

**As** a reviewer, **I want** every encode to carry provenance **so that** I can verify which checkpoint, device and preprocessing ran.

Acceptance:

- `result["provenance"]` includes model id/version, checkpoint SHA-256, resolved device, input format, modality, sampling rate and the preprocessing dict the adapter reports.

## US-5 — New model contributor: add a model without touching core

**As** a contributor, **I want** to add a model by dropping in a manifest + adapter **so that** the runtime core stays stable.

Acceptance:

- A YAML manifest in `obrian/manifests/` plus an adapter class implementing `BaseModelAdapter` is sufficient; `Registry` picks it up automatically. For braindecode-family EEG models, subclass `BraindecodeEegAdapter` and declare constants only.

## US-6 — Researcher: inspect recordings without writing loader code

**As** a neuroscience researcher, **I want** to browse my recordings in OBrian Desktop — see channels, events, sensor layout and signal — **so that** I can sanity-check data before spending GPU time on inference.

Acceptance:

- Import `.npy`/MNE files by picker, multi-select or drag & drop; metadata-only inspection never loads signal data into memory.
- The signal viewer reads bounded, decimated windows; pan/zoom and channel toggles stay responsive on large files.
- File-native events/annotations and user annotations appear on one timeline; annotations persist across sessions and survive file moves (relink).
- Unsupported formats (CIFTI/GIFTI/MGZ, and volumes anywhere a `BrainRecording` is required) show an explicit reason, never a silent empty view; NIfTI files can additionally be browsed and slice-previewed from the Datasets page.

## US-7 — Researcher: compare two recordings before an experiment

**As** a researcher running a benchmark, **I want** to line up two recordings' metadata side by side **so that** I don't accidentally compare incompatible montages or sampling rates.

Acceptance:

- The Compare tab shows factual per-field differences (modality, format, sfreq, channels, duration, units, …) with differing rows highlighted.
- The UI states that matching formats do not imply scientific comparability — comparison is metadata, not inference.
