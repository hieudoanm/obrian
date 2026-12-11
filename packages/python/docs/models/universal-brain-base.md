# Universal Brain — technical assessment

Sources inspected (2026-12-11):

- Model card: https://huggingface.co/facebook/universal-brain-base
- Code: https://github.com/facebookresearch/universal-brain (MIT licence)
- Family: xtiny, tiny, small, base (this checkpoint), large (coming soon)

## Facts verified from the model card

- One encoder checkpoint per device family on HF; `facebook/universal-brain-base` is the Base encoder (12 layers, width 768, ~85M encoder params, ~130M with input projection). Weights are F32 safetensors, licence **CC BY-NC 4.0** (non-commercial). Code is MIT.
- Official usage requires the `universal_brain` package (`pip install git+https://github.com/facebookresearch/universal-brain`), Python 3.12+, and the Meta `neuroai` packages (NeuralSet, NeuralTrain, NeuralFetch, NeuralBench) from their December 2026 release. It is **not** a `transformers`-loadable model.
- Public API (from the model card, verbatim):

  ```python
  from universal_brain import load_encoder, load_processor

  processor = load_processor("hf://facebook/universal-brain-base", device="eeg")
  encoder = load_encoder("hf://facebook/universal-brain-base", device="eeg")

  inputs = processor(path, starts=[0, 8, 16], duration=8)  # windows
  tokens = encoder(**inputs)  # (windows, C x patches, 768)
  ```

  `device=` selects the recording device: `"eeg"`, `"meg"`, `"ieeg"`, `"fnirs"`, `"fmri"`. `load_encoder(..., representation="registers")` returns 4 register tokens instead of patch tokens. `hf://repo@<revision>` pins a revision.

- The processor accepts any file MNE can read (or a CIFTI file for fMRI) and reproduces the pretraining preprocessing itself: resampling, band-pass + notch filters, per-channel robust scaling, channel-description tensors (MNI305 positions etc.). Preprocessing parameters live in the checkpoint's `config.json` under `brain_model_config.tokenizers.<device>`.

## Per-device expectations (from the model card)

| Device | Sampling | Window | Token | Channel description |
| --- | --- | --- | --- | --- |
| EEG | 200 Hz | 8 s | 0.5 s/channel | 3D MNI305 position (m) |
| MEG | 200 Hz | 8 s | 0.5 s/sensor | 8 values: position (3), direction (3), mag/grad one-hot (2) |
| iEEG | 500 Hz | 8 s | 0.5 s/contact | head-frame position (m) |
| fMRI | 1 Hz | 16 s | 2 s/Glasser parcel | 91k fs_LR CIFTI order |
| fNIRS | 5 Hz | 16 s | 2 s/pair | pair midpoint MNI305 (m) |

## Adapter design consequences

- The adapter is a thin wrapper: `load_processor` + `load_encoder` per device, `processor(path, starts=..., duration=...)`, `encoder(**inputs)`. No custom checkpoint loading.
- `encode()` in our API maps to "token extraction". Downstream decoding (classification etc.) requires trained heads we do not ship — so the manifest advertises `encode` only.
- The processor itself does filtering/scaling. Our runtime must therefore pass recordings through _unmodified_ and record that the model-side processor owns preprocessing. We still validate modality/fs/channel counts up front so errors are clear.
- The processor takes a **file path** readable by MNE. Our `BrainRecording` data layer therefore needs a path-based input for fif/edf, and we document that in-memory arrays are not yet supported by the upstream processor (limitation to revisit).
- Device selection: pass through to torch device (`cpu`, `mps`, `cuda`); the upstream API may have its own device handling — verify at integration time.
- The upstream package is installed from GitHub and pulls Meta-internal-ish `neuroai` deps; availability on PyPI as of 2026-12 is unverified. The adapter imports it lazily and raises a clear `ModelDependencyError` when missing, so the rest of the runtime works without it.
- Licence: weights CC BY-NC 4.0 — `obrian pull` must surface this; manifest records it.

## Open risks

1. `neuroai` package availability/installability on this machine — blocks real inference.
2. Whether `load_encoder` accepts a local snapshot path in addition to `hf://` — we download via `huggingface_hub` ourselves and may pass the local dir; verify against upstream source when the package is installable.
3. fMRI requires CIFTI/fs_LR inputs — our v0.1 data layer covers eeg/meg/ieeg/fnirs via MNE; fMRI adapter path stays declared but untested.
