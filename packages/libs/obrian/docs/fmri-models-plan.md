# fMRI foundation model expansion plan

> **Status: complete (2026).** fMRI coverage reached 31 models — beyond the ~30 target — including brainlm/brainlm-650m, cortexmae, braingfm, brainsemantoks, fmri-lm, fbert, braindit, brain-jepa, neurostorm, omnifmri, brainmass, brainsymphony, swift, neuromamba-small/base/medium and mnemodyn-orion-333/424/450/450-ukbiobank. Sections below are the historical working notes of the expansion.

Goal: grow OBrian's fMRI coverage from 1 model (`brainlm`, A424 parcellated time series only) to ~30 fMRI foundation models, prioritising models with public code and downloadable weights.

Sources:

- Systematic review (37 models): `docs/references/md|tei/AI Foundation Models for Functional MRI.*`
- Benchmark harness + extra implementations: https://www.epics-lab.ca/BrainFMBench/ (`epics-lab/BrainFMBench`)

## Ingestion tiers

Adapters need an `encode()` path from a `BrainRecording` to embeddings. fMRI inputs fall into three contracts:

- **Tier A — parcellated ROI time series** (`.npy`/`.npz`, regions × time). Same contract as `brainlm` (A424 = Schaefer-400 + Tian-50). Cheapest to support; atlas mapping is the main per-model work.
- **Tier B — functional connectivity matrices** (regions × regions). Derivable from Tier-A input (correlation of parcellated series); several models consume connectomes directly.
- **Tier C — 4D BOLD volumes** (X × Y × Z × T, NIfTI). Requires NIfTI/CIFTI ingestion — currently NOT implemented (see AGENTS.md known limits). Defer until Tier A/B are exhausted.

## Candidate models (~32)

Verification status: ✅ public repo confirmed in review/bench · 🔶 repo likely, needs checking · ❓ abstract-only, verify before committing.

### Tier A — ROI time series

| # | Model | Repo / source | Status |
| --- | --- | --- | --- |
| 1 | `brainlm` | existing adapter | ✅ done (A424 `.npy`) |
| 2 | `swft` | SwiFT transformer, voxel-based upstream — check ROI variant | 🔶 |
| 3 | `brain-jepa` | gradient-positioning + spatiotemporal masking | 🔶 |
| 4 | `fmri-lm` | github.com/yuxiangwei0808/fMRI-LM | ✅ |
| 5 | `mv-brainfm` | github.com/AngusMonroe/MV-BrainFM (multi-view, arbitrary atlases) | ✅ |
| 6 | `brain-gfm` | graph FM, 8 parcellations | 🔶 |
| 7 | `brain-moe` | mixture-of-experts brain FM | 🔶 |
| 8 | `slim-brain` | github.com/OneMore1/SLIM-Brain2026 | ✅ |
| 9 | `omni-fmri` | github.com/OneMore1/Omni-fMRI (atlas-free) | ✅ |
| 10 | `bdo` | masked ROI modeling | 🔶 |
| 11 | `sstfm` | spatiotemporal transformer | 🔶 |
| 12 | `pi-fc` | individual-specific FC, contrastive | 🔶 |
| 13 | `metsk` | meta-transfer SSL | 🔶 |
| 14 | `mnemo-dyn` | wavelet-parameterized operator | 🔶 |
| 15 | `brain-harmony` | morphology+function 1D tokens | 🔶 |
| 16 | `fm-app` | fMRI→sMRI phenotype transfer | 🔶 |
| 17 | `neurostorm` | prompt-tuned FM | 🔶 |
| 18 | `genbrain` | github.com/real-JohnYoung/GenBrain-... (multimodal generative) | ✅ |
| 19 | `brain-semantoks` | github.com/SamGijsen/Brain-Semantoks | ✅ |
| 20 | `tribe-v2` | github.com/facebookresearch/tribev2 | ✅ |

### Tier B — connectivity / graph inputs

| # | Model | Notes | Status |
| --- | --- | --- | --- |
| 21 | `large-connectome-model` | connectome sequences, multitask | 🔶 |
| 22 | `brain-csd` | hierarchical MoE connectome synthesis | 🔶 |
| 23 | `stptf` | spatiotemporal pretrained transformer | 🔶 |
| 24 | `mlgsl` | multi-level graph SSL | 🔶 |
| 25 | `fmri-pte` | post-traumatic epilepsy prediction | 🔶 |
| 26 | `hgfm` | hypergraph FM for diagnosis | 🔶 |
| 27 | `gtbfm` | graph transformer brain FM (ICA networks) | 🔶 |
| 28 | `brainmass` | masked-regressor reconstruction | 🔶 |
| 29 | `bfm` | whole-brain dynamics forecasting | 🔶 |
| 30 | `brain-sn` | stochastic-optimal-control dynamics | 🔶 |
| 31 | `foundation-virtual-brain` | individualized pd stimulation response | 🔶 |
| 32 | `cortexmae` | flat-map ViT (borderline Tier C) | 🔶 |

### Bench-only extras (evaluate, likely structural-MRI — probably exclude)

`brain2vec`, `neurovfm`, `neuro-jepa`, `dinov3d-neuro`, `simclr3d`, `swinbrain`, `uncnn`, `anatcl`, `fomo26-amaes`, `nnfoundation` — BrainFMBench's About says structural MRI; verify modality before including.

### Deferred — Tier C (4D volumes, needs NIfTI ingestion)

`swiFT v2`, `neuro-mamba`, `brain-sf`, `omni-fmri` voxel path. Revisit after NIfTI support lands.

## Per-model work checklist

For each accepted model:

1. Confirm public weights + inference code (record repo + revision + licence).
2. Define input contract: atlas/parcellation, TR handling, normalisation.
3. `src/obrian/models/adapters/<name>/` adapter (`load`/`encode`/`get_info`).
4. `src/obrian/manifests/<name>.yaml` — modalities `["fmri"]`, honest `verification` block (implemented vs tested vs inference_verified).
5. `fmri` extra deps if the model needs them beyond `models` extra.
6. Unit tests (weight-free) + manifest contract tests; bump the hardcoded model count in `tests/unit/test_claims.py` (currently asserts 60) and public model tables in README/RELEASE/landing.
7. Real-inference notebook under `examples/models/single/` when hardware verification is possible (MPS).

## Selected first batch (verified 2026-12)

Repo/weight survey results: of the 8 originally-confirmed repos, only Brain-Semantoks was easy — the rest are voxel-level 4D, weightless, or wrong-direction. BrainFMBench models are structural MRI, excluded.

**Batch 1 = BrainLM extension + CortexMAE** (new):

- `brainlm` — already implemented (A424 `.npy`); extend as needed.
- `cortexmae` — **implemented** (adapter + manifest + `cortexmae` extra; contract-tested, Tier-3 inference pending). `pip install cortex_mae`; `CortexMAE.from_pretrained("cortex_mae_parcel")` consumes Schaefer-400 parcellated time series — Tier A contract. Weights on HF `medarc/CortexMAE` (~1.2 GB ViT-B checkpoints), code Apache-2.0, weights CC-BY-NC-4.0. Repo: github.com/MedARC-AI/CortexMAE (61★). Input: `(400, T)` `.npy`; adapter feeds a `(T, 400)` dict sample to `run_embedding` (bypasses upstream CIFTI readers). Note: upstream `Transform` resamples to TR=1.0 s — adapter passes the recording's real TR. `cortex_mae` pins `torch<2.13`, which downgraded the shared `uv.lock` torch 2.15→2.12.1.

Status of the other five (verified 2026-12-14):

- `braingfm` — **implemented** (62nd adapter; MPS-verified via `examples/models/single/` notebook). GitHub-hosted 40 MB checkpoint; required adding `source: url` artifact support to `core/downloader.py`. Input: Schaefer-100 FC matrix.
- `mnemodyn` — **deferred (hard)**. Lightning checkpoint + `coe` package + wavelet/ROI preprocessing pipeline; inputs are CIFTI `.dtseries.nii` parcellated by their own atlas scripts. Weights CC-BY-NC-4.0 (HF card; repo LICENSE should be rechecked). Variants Orion_333/424/450 would each be separate model IDs per family convention.
- `brain-jepa` — **deferred (weights)**. Official repo `Eric-LRL/Brain-JEPA` releases checkpoints only via Google Drive; HF `eugenehp/brainjepa` safetensors is a third-party conversion for a Rust (Burn) runtime — unverified provenance. Needs 450-ROI input (Tian-50 + Schaefer-400) + per-ROI median/IQR normalisation params that are not released.
- `brainlm` — already implemented; no change needed this batch (650M variant needs flash-attention — stays unsupported).
- `brainmass` — **dropped**. Repo `podismune/BrainMass` returns 404 — no public code/weights found.

- `brainsemantoks` — **implemented** (63rd adapter; MPS-verified via `examples/models/single/` notebook). HF `SamGijsen/Brain-Semantoks` weights Apache-2.0; vendored `simdino.py` + `model/` into `obrian/vendor/brainsemantoks/`. Input: `(457, T)` = Schaefer-400 (7-network order) + Tian-3 + Buckner-7, TR 2.0 s, per-ROI z-score, 100-TR crops -> 1536-d `cls_avg`.
- `fmri-lm` — **implemented** (64th adapter; MPS-verified via `examples/models/single/` notebook). HF `stanjsx/fMRI-LM-B-Qwen3-0.6B` `vq-contrastive/ stage1-tokenizer.pt` (~0.95 GB); vendored `quantizers/` + `brain_encoder/` into `obrian/vendor/fmrilm/`. Input: `(450, T)` Schaefer-400+Tian-S3, TR 2.0 s, robust z-score, 160-TR windows -> 768-d pooled encoder features + VQ codebook indices. Stage-2 Qwen3 LM not included. Licence: research use only (upstream).

### Batch 3 — count completion (65th/66th, non-fMRI EEG)

- `spera-eeg` — **implemented** (65th adapter; MPS-verified via `examples/models/single/` notebook). HF `sees4321/SPERA_EEG` (CC BY-NC 4.0); vendored 6 custom-code files into `obrian/vendor/spera/`. Any EEG montage: coords resolved from channel names via MNE standard_1005; 200 Hz, per-channel z-score, clip ±15, 1-s patches (<=4096 tokens) -> 896-d pooled embedding.
- `neuralace-eeg` — **implemented** (66th adapter; MPS-verified via `examples/models/single/` notebook). HF `Neuralace-AI/eeg-encoder-41ch-120hz` (CC BY-NC 4.0); vendored 4 custom-code files into `obrian/vendor/neuralace/`. Any montage -> 41 sites via the upstream feature extractor (notch, 0.1-75 Hz band-pass, 120 Hz resample); µV input -> 768-d frame embeddings (30 fps), mean-pooled.

Rejected candidates this round: `fracapuano/EEGViT` (undocumented fixed (129,14) 'image' input, binary classifier, empty model card); `delta-tj/EEGFoundation` (.pth weights, no licence/model card details); Brain-JEPA HF safetensors (third-party Rust conversion, unverified).

Convention note: each checkpoint/variant is its own model ID (universal-brain-* style) — e.g. future `cortexmae-flat`, `mnemodyn-orion-450` would be separate manifests/adapters.

## Open questions

- Input normalisation: z-score per ROI? per-vertex? per-subject? Each model's upstream preprocessing must be recorded in provenance.
- Atlas flexibility: A424-only vs arbitrary parcellations (Schaefer-N, Tian-N, Harvard-Oxford). `mv-brainfm`/`brain-gfm` support multiple atlases — decide whether manifests declare a required atlas.
- Which subset makes the first milestone? Proposal: the 8 ✅-repo models first (fmri-lm, mv-brainfm, slim-brain, omni-fmri, genbrain, brain-semantoks, tribe-v2, + swft if ROI path exists), then Tier B.

## Status update — 66 adapters (all MPS-verified)

All six newest adapters shipped with executed Tier-3 notebooks (`examples/models/single/{cortexmae,braingfm,brainsemantoks,fmri-lm, spera-eeg,neuralace-eeg}.ipynb`, Apple Silicon MPS):

- `cortexmae` → `(50, 1, 768)`; `braingfm` → `(1, 512)`; `brainsemantoks` → `(4, 1536)`; `fmri-lm` → `(2, 768)`; `spera-eeg` → `(1, 896)`; `neuralace-eeg` → `(1, 768)`.

Bugs found by real inference and fixed: HF subdirectory artifact verification in `core/model_manager.py` (`vq-contrastive/...` paths), `quantizer.`-prefixed fMRI-LM checkpoint keys, MPS float64 coords in `spera-eeg`.

## Next goal: 90 adapters

Priority order for new candidates: **fMRI > fNIRS > OPM-MEG > MEG > iEEG > EEG**. Work in packs of ~6 with executed notebooks per pack. Tier C (NIfTI 4D ingestion) remains the biggest fMRI unlock (omni-fmri, slim-brain, neurostorm, swift) but is deferred.
