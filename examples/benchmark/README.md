# OBrian Benchmark Lab — examples

Runnable Jupyter notebooks demonstrating `obrian.benchmark`: compare pretrained brain models on recordings grouped by each model's declared input contract and measure latency, memory, output shape and (optionally) embedding geometry — with full provenance and `.obrian` persistence.

## Setup

```bash
cd examples/benchmark
uv sync
uv run jupyter lab
```

Or headless:

```bash
make run NB=compare_models_eeg.ipynb
```

## Notebooks

| Notebook | What it shows |
| --- | --- |
| `compare_models_eeg.ipynb` | EEG: 40 models across 16 recording variants grouped by input contract |
| `compare_models_meg.ipynb` | MEG: MEGXL vs BBL (the only two MEG adapters today) |
| `compare_models_ieeg.ipynb` | iEEG: 14 models across 6 recording variants (array + `.fif` w/ locs) |
| `compare_models_fnirs.ipynb` | fNIRS: 4 models across 3 recording variants (hbo/hbr pairing) |
| `compare_models_fmri.ipynb` | fMRI: BrainLM on parcellated BOLD (424 parcels, 200-TR windows) |

## Before you run

1. **Pull the models** — checkpoints are large and are _not_ committed:

   ```bash
   uv run obrian pull cbramod eegdino-small eegdino-medium neurorvq pratibha2 labram brainof \
     codebrain biot-prest biot-shhs biot-six-datasets \
     signaljepa-pretrained signaljepa-prelocal signaljepa-contextual signaljepa-postlocal \
     signal-jepa-without-chans signal-jepa \
     steegformer-base steegformer-large steegformer-largev2 steegformer-small \
     sleepfm sleepfmstager samba-2s samba-100s bendr mirepnet eegpt zuna braintokenizer epint \
     reve universal-brain-base universal-brain-small universal-brain-tiny universal-brain-xtiny \
     brainomni-base brainomni-tiny luna                                       # EEG notebook
   uv run obrian pull megxl bbl               # MEG notebook
   uv run obrian pull brainbert brant duin mapa \
     mvpformer-m-pretrained mvpformer-m-swec mvpformer-s-fnusa mvpformer-s-mayo \
     mvpformer-s-swec mvpformer-s \
     corteg-small corteg-stanford-pooled diver-01s-tiny diver-1s-small     # iEEG notebook
   uv run obrian pull geonirs-base geonirs-large jungmae mtrenirs          # fNIRS notebook
   uv run obrian pull brainlm                                               # fMRI notebook
   ```

2. **Provide a recording.** Each notebook looks for a file under `data/` first and falls back to a clearly-labelled **synthetic** recording so the API flow is runnable without a dataset. For real results, drop an EDF/FIF/ BDF/etc. file into `data/` — see the notebook's "Load recording" section for public dataset suggestions.

3. Install the viz extras are already included (`obrian[benchmark]` → matplotlib, pandas, scikit-learn). UMAP/t-SNE are optional and not used by default.

## What a benchmark measures — and what it doesn't

- **Does**: per-model load time, warm-up vs measured `encode` latency (median/mean/std over N runs), process-RSS memory deltas, output category/shape/dtype, compatibility verdicts, provenance, and a `.obrian`-saved experiment you can reload later.
- **Doesn't**: claim which model is _scientifically_ better. Different embedding spaces are never merged into one scatter; PCA panels are per-model and labelled as visualisation, not evaluation.

Figures export at **16:9** (PNG + SVG) via `results.export_figures()` for slides/social sharing.
