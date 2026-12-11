Every `encode()` — CLI, SDK or REST — returns a provenance record alongside the output. It answers "what exactly ran, on what data, with which weights" well enough to reproduce the result.

## What it records

- **Model identity** — id, manifest version, checkpoint SHA-256 (computed once at `obrian pull` time and stored in `metadata.json`).
- **Runtime environment** — obrian version, Python version, torch version.
- **Execution** — resolved device, input format, modality, sampling rate, UTC timestamp.
- **Processing** — the adapter's preprocessing dict (window sizes, resampling, scaling) and the inference params you passed.

## Field reference

```json
{
  "model_id": "biot-six-datasets",
  "model_version": "latest",
  "checkpoint_hash": "sha256:…",   // or {file: hash} map for multi-file models
  "runtime_version": "0.0.1",
  "python_version": "3.12.7",
  "torch_version": "2.8.0",
  "device": "cpu",
  "input_format": "fif",
  "modality": "eeg",
  "sampling_rate": 250.0,
  "preprocessing": { "resample_to": 250, "window_s": 5, ... },
  "inference_params": { "channels": ["Fp1", "Fp2"] },
  "timestamp": "2026-12-11T10:23:45.123456+00:00"
}
```

`checkpoint_hash` collapses to a single value when the model has one artifact, a per-file map when it has several, `null` when unknown. `preprocessing` comes from the adapter's output dict (falling back to recording metadata); `inference_params` is the kwargs you passed to `encode()`.

`write_provenance()` can persist the record to JSON for audit trails — used internally for experiment logging.

## Privacy

Recording _contents_ are never recorded — only metadata (format, modality, sampling rate, duration). Channel names appear only if you passed them as inference params. Nothing leaves the machine: provenance is assembled locally and returned in the encode result.
