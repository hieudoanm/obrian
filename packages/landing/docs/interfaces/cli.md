`obrian` is the primary interface. Commands print human tables by default; registry-facing commands accept `--json` for machine-readable output.

## Conventions

- Runtime errors print `error: …` to stderr and exit **1**; usage errors exit **2**.
- `--json` output goes to stdout as JSON — safe to pipe.
- All state lives under `~/.obrian/` — see [configuration](/docs/reference/config/).

## `obrian version`

Print the package version.

```bash
$ obrian version
obrian 0.0.1
```

## `obrian search [query]`

| Flag          | Default | Description                    |
| ------------- | ------- | ------------------------------ |
| `query` (arg) | —       | Filter by name, id or modality |
| `--json`      | false   | Machine-readable manifest list |

Prints a table of NAME / VERSION / MODALITIES / CAPABILITIES / STATUS / LICENSE. `--json` emits the full manifest objects.

```bash
$ obrian search eeg
NAME            VERSION  MODALITIES  CAPABILITIES  STATUS        LICENSE
biot-six-datasets            …        eeg         encode        experimental  …
```

## `obrian pull <id>`

Download a model's artifacts into `~/.obrian/models/<id>/checkpoints/` and write `manifest.yaml` + `metadata.json` (licence + checkpoint SHA-256 hashes). Fails with `AlreadyInstalledError` if the model is already installed — `obrian rm` first.

```bash
$ obrian pull universal-brain-base
pulled universal-brain-base (340.2 MB) -> ~/.obrian/models/universal-brain-base
```

## `obrian list`

Installed models only (NAME / VERSION / SIZE / STATUS). `--json` emits `{id, version, size_bytes}` entries.

## `obrian show <id>`

Manifest metadata from the registry: name, version, provider, modalities, capabilities, status, licence (code + weights), supported devices, an installed flag, and the description. `--json` dumps the full [manifest schema](/docs/reference/models/#manifest-schema).

## `obrian inspect <id>`

Metadata-only by default: reads the manifest, pull-time integrity metadata and the adapter's unloaded `get_info()`. It does **not** download weights, create a runtime or load a checkpoint, so it works before `obrian pull` and without the model's optional dependencies installed. Adapter problems are reported as structured `{status, error: {stage, category, type, message}}` evidence; see [errors](/docs/reference/errors/#obrian-inspect-errors).

`--json` emits the full description, including the per-modality `verification` block and the `published_modalities` vs `modalities` distinction. `--runtime` is the explicit opt-in path: it loads weights, prints live diagnostics, then unloads; a load or `get_info()` failure exits non-zero and still attempts to unload.

## `obrian run <id>`

| Flag | Default | Description |
| --- | --- | --- |
| `-i, --input` | required | Recording file (.fif, .edf, .npy, …) |
| `-m, --modality` | auto | Override the recording's modality |
| `-t, --task` | `encode` | Only `encode` exists in v0.1 |
| `-d, --device` | `auto` | `cpu` \| `mps` \| `cuda` \| `auto` |
| `-c, --channels` | — | Comma-separated channel names to select (explicit, never automatic) |
| `-p, --parcellate` | — | Parcellate a voxel NIfTI volume to an atlas ROI series first (e.g. `schaefer400`; requires the `[parcellate]` extra) |
| `-o, --output` | — | Save embeddings + metadata to `.npz` |
| `--metadata` | — | Write the provenance record as JSON to this path |
| `--json` | false | Emit `{model, task, metadata}` with shape/dtype |

```bash
$ obrian run biot-six-datasets -i rec.fif -m eeg -c Fp1,Fp2,Fpz -d mps
encoded biot-six-datasets with eeg
  device: mps
  shape:  [1, 3, 160]
  dtype:  float32
```

## `obrian ps`

Models currently loaded in this process (NAME / DEVICE). `--json` emits the raw state entries. Shares state with the REST server via `runtime-state.json`.

## `obrian rm <id>`

Delete an installed model and its checkpoints. Prompts for confirmation unless `-y/--yes` is passed.

## `obrian bench`

Runs the probe benchmark: frozen `encode()` embeddings scored with a logistic-regression probe over public datasets (MOABB motor-imagery/P300 for EEG, OpenNeuro ds007554 N-back for fNIRS, Haxby object-viewing parcellated to Schaefer-400 for fMRI, NEMAR nm000182 for iEEG), producing a versioned `leaderboard.json`.

| Flag           | Default            | Description                        |
| -------------- | ------------------ | ---------------------------------- |
| `-t, --tasks`  | all registered     | Comma-separated task ids           |
| `-m, --models` | `all`              | `all` or comma-separated model ids |
| `--modalities` | all                | Comma-separated modalities         |
| `-d, --device` | `auto`             | Device for embedding extraction    |
| `-o, --output` | `leaderboard.json` | Leaderboard JSON path              |

Splits: `cross-subject` (grouped K-fold by subject — the ranking metric), `within-subject` (per-subject stratified, averaged — no leakage), `pooled-mixed` (reference only). `obrian bench-merge` merges shard results from distributed runs.

## `obrian probe <id>`

Train a downstream probe on your own labelled recordings — the model stays frozen, embeddings feed a linear probe:

```bash
obrian probe biot-six-datasets --labels trials.csv
```

The CSV carries `path,label` columns plus an optional `subject` column; labels are integer class indices. Evaluation uses the benchmark lab's honest split protocol: cross-subject folds when subjects exist, per-subject within-subject where feasible, and pooled-mixed reported for reference only (subjects leak across train/test — never a ranking metric). Flags: `--modality/-m`, `--device/-d`, `--batch-size`, `--output/-o` report JSON, `--json`. Requires the `[benchmark]` extra (scikit-learn).

## `obrian leaderboard`

Sweep models over your own labelled recordings into one cross-model leaderboard — same frozen-embedding probe, same splits, same data for every model:

```bash
obrian leaderboard --labels trials.csv --models biot-six-datasets,eegnetv4 --markdown board.md --output board.json
obrian leaderboard --labels trials.csv --verified --modality eeg
```

`--models` takes a comma-separated list; `--verified` sweeps every inference-verified model matching `--modality`. The task id comes from the CSV filename. A model that fails to load or encode is a leaderboard row with the failure reason — never a silent omission. Ranking follows the board convention (cross-subject balanced accuracy headline, pooled-mixed never a ranking metric); `--output` writes the versioned `obrian-leaderboard/1` JSON and `--markdown` a paste-ready table. Requires the `[benchmark]` extra (scikit-learn).

## `obrian stream <id>`

Encode a live LSL stream window by window:

```bash
obrian stream biot-six-datasets --name "BrainVision RDA" --window-s 4 --step-s 2 --output live.npz
```

Exactly one stream must match `--name`/`--type` — multiple matches or none both fail, streaming never guesses. Windows cut fixed sample counts from the live buffer; overlapping strides retain data; if inference falls behind real time the backlog is dropped _explicitly_ and reported per window, never silently. Irregular-rate streams are refused — windowed inference needs a fixed-rate physiological stream. Runs until Ctrl-C unless `--max-windows` is given; `--output` writes stacked embeddings plus per-window LSL timestamps. `--outlet` publishes embeddings back onto the LSL network as an irregular-rate stream (`<model>-embeddings`, override with `--outlet-name`), each sample timestamped with its source window's end time so downstream consumers can align them with the raw stream; multi-dimensional embeddings flatten row-major and a mid-stream shape change is an error, never silent. Encode latency is measured per window and summarized at exit against the stride — falling behind real time is visible, never hidden. Requires the `[lsl]` extra (pylsl).

## `obrian serve`

| Flag           | Default     | Description                  |
| -------------- | ----------- | ---------------------------- |
| `--host`       | `127.0.0.1` | Bind address — keep it local |
| `--port`, `-p` | `11435`     | Port                         |

Starts the FastAPI server (requires the `[serve]` extra). See [REST API](/docs/interfaces/api/) for endpoints.
