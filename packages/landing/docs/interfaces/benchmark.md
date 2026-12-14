# Benchmark Lab

`obrian.benchmark` compares several pretrained brain models on **one identical recording** and measures what actually differs: load time, inference latency, memory, output shape — with full provenance and `.obrian` persistence.

It is an orchestration layer over `BrainRuntime` — no model logic lives in the benchmark package, and compatibility is checked _before_ any weights load.

## Install

```bash
pip install "obrian[benchmark]"   # matplotlib + pandas + scikit-learn
```

Core benchmarking needs no extra — only plots, `summary_frame()` and embedding projections do. Jupyter is never required by the SDK.

## Quickstart

```python
import obrian as obr
from obrian.benchmark import Benchmark, BenchmarkConfig

runtime = obr.BrainRuntime()
recording = obr.BrainRecording.from_file("data/eeg.edf")

benchmark = Benchmark(
    runtime=runtime,
    recording=recording,
    models=["cbramod", "eegpt", "labram"],
    config=BenchmarkConfig(device="cpu", warmup_runs=1, measured_runs=3),
)
results = benchmark.run()
```

Models run **sequentially, in order**. `Benchmark` accepts a `BrainRecording` or a file path; `models` are registry ids (pull them first with `obrian pull`).

## Configuration

| field | default | meaning |
| --- | --- | --- |
| `device` | `"auto"` | forwarded to `runtime.load` |
| `warmup_runs` | `1` | warm-up `encode` calls, excluded from latency stats |
| `measured_runs` | `3` | timed runs → median/mean/std/min/max |
| `execution` | `"sequential"` | only supported mode |
| `retain_outputs` | `true` | keep output arrays (embedding views + full save) |
| `measure_memory` | `true` | process-RSS deltas, method-labelled |
| `measure_latency` / `measure_load_time` | `true` | `perf_counter` timing; CUDA sync when applicable |
| `continue_on_error` | `true` | `false` aborts the run on first failure |
| `strict_compatibility` | `false` | `true` also skips `unknown` verdicts |
| `inference_params` | `{}` | forwarded to every `encode` call |

## Compatibility gate

`inspect_compatibility` runs per model **before loading**:

- `compatible` → runs
- `requires_preprocessing` → **skipped**, `skip_reason` names the transform
- `incompatible` → **skipped**
- `unknown` → runs with a warning (`strict_compatibility=True` skips it)

The benchmark never silently preprocesses — transform the recording explicitly (`resample`, `select_channels`, `crop`) and re-run.

## Results

```python
results.summary()           # list[dict] — one row per model
results.summary_frame()     # pandas DataFrame
results.to_dict()           # full projection
```

Columns: model, status, compatibility, device, load_s, median/mean/std latency, memory_bytes, output category/shape/dtype, error. There is **no composite winner score** — fastest is not scientifically best.

`BenchmarkResult` also carries the experiment id, timestamps, effective config, a **recording content fingerprint** (SHA-256 over metadata + array bytes), environment info (Python/OBrian/NumPy/torch versions, platform) and per-model provenance.

## Visualisations — 16:9 export

All figures are 16:9 matplotlib canvases returned as `Figure` objects:

```python
results.plot_latency()              # median ± std
results.plot_memory()               # RSS delta; 'n/a' when unmeasurable
results.plot_output_dimensions()    # last-dim size by output category
results.plot_embeddings(method="pca")   # per-model independent projection
```

`plot_embeddings` needs retained embedding outputs with ≥3 rows per model; each model is projected **independently** — embedding spaces are never merged. `method="umap"` requires `umap-learn`.

For slides or social posts:

```python
results.export_figures("figs", formats=("png", "svg"), dpi=150)
# figs/benchmark_latency.png/.svg, benchmark_memory.*, benchmark_output_dimensions.*
# (+ benchmark_embeddings_pca.* when usable embeddings exist)
```

## Persistence

```python
bundle = results.save("run.obrian")       # benchmark.json + arrays.npz
reloaded = BenchmarkResult.load(bundle)   # restores everything, no pickle
```

`save(include_outputs=False)` writes a metadata-only bundle. The archive preserves config, recording fingerprint, model identities/versions, checkpoint revisions, raw latency samples, memory methods and all warnings/errors.

## Failure handling & cancellation

One model's failure becomes `status="error"` on its `BenchmarkModelResult` — earlier results survive and the experiment is marked `partial`. `continue_on_error=False` skips the rest instead. `benchmark.cancel()` stops cleanly between models/runs.

The benchmark unloads a model **only if it loaded it** — models you already had loaded stay loaded.

## CI execution

`.github/workflows/workers.yaml` executes the benchmark notebooks end-to-end on real checkpoints (CPU) — manual `workflow_dispatch` only, results + figures uploaded as artifacts. Trigger locally:

```bash
./scripts/github-action-work.sh          # both EEG + MEG notebooks
./scripts/github-action-work.sh eeg      # EEG only (cbramod, eegpt, labram)
./scripts/github-action-work.sh meg      # MEG only (megxl, bbl)
```

Notebooks live in `examples/benchmark/` (`compare_models_eeg.ipynb`, `compare_models_meg.ipynb`).

## Limitations

- **Single recording only** — no dataset/batch benchmarking (`encode_batch` covers that) and no parallel execution.
- **Memory is process RSS**, not per-model GPU memory; unmeasurable platforms report `n/a`, never `0`.
- **Latency is end-to-end `encode`**, including Python/adapter overhead.
- **`unknown` compatibility is common** — most manifests lack a full `input` contract.
- **Output categories are key-based heuristics**, not semantic claims.
- **Embedding views are visualisation only** — no similarity metrics or scientific equivalence claims.
