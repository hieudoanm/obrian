# BIOT — second adapter assessment

Sources inspected (2026-12-11):

- Checkpoint: https://huggingface.co/braindecode/biot-pretrained-six-datasets-18chs (BSD-3-Clause, 3.44M params, safetensors)
- Code: `braindecode` package (`braindecode.models.BIOT`), paper arXiv:2305.10351
- Original: https://github.com/ycq091044/BIOT

## Verified facts

- Loads via `BIOT.from_pretrained(repo)` — standard PytorchModelHubMixin, accepts a plain HF repo id **or a local snapshot dir** (confirmed: "Loading weights from local directory" when using the `obrian pull` snapshot).
- Config: `sfreq=200`, `n_chans=18`, `n_times=1000` (5 s windows), `n_outputs=2` (supervised heads from TUH/TUEV etc. — not used; we take `return_features`).
- `forward(x, return_features=True)` returns dict with `features`, `cls_token`, `tokens`, `embedding` — we expose `embedding` (256-d per window).
- Pretraining data is heterogeneous EEG (SHHS, PREST, CHB-MIT, IIIC, TUAB, TUEV) — channel identities are positional, not a fixed montage.

## Adapter decisions (explicit, recorded in provenance.preprocessing)

- **EEG only** for this checkpoint.
- **Exactly 18 channels required.** If the recording has a different count, the caller must pass `channels=[names...]` (case-sensitive) to select a subset — no silent channel dropping/padding.
- **Resample to 200 Hz** when needed (scipy FFT resample).
- **Scale**: per-channel divide by 95th-percentile |x| (OpenEEGBench's documented normalisation for this model).
- **Windowing**: non-overlapping 5 s windows; embeddings returned per window `(n_windows, 256)`.

## What this proved about the abstraction

The `BaseModelAdapter` contract held: Universal Brain delegates preprocessing to its upstream `load_processor` (path-in, tokens-out), while BIOT needs the adapter itself to do channel selection, resampling, scaling and windowing. Both fit `load/unload/validate_input/encode/get_info` without core changes — the only runtime tweak was letting adapters return a `preprocessing` dict that flows into provenance.

## Known limits

- The 18-channel requirement is strict; most clinical EEG montages won't match without explicit `--channels` selection. A channel-mapping strategy (like braindecode's `channel_strategy`) is future work.
- p95 scaling is the eval normalisation, not necessarily the pretraining one — embeddings are usable but absolute values aren't calibrated.
- `n_outputs=2` classification head exists upstream but is task-specific (abnormal/normal EEG); not exposed — only `encode` is advertised.
