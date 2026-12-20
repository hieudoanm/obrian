# OBrian Benchmark Lab

Reproducible benchmarking for pretrained brain models: run several models on **one identical recording** and measure what actually differs — load time, inference latency, memory, output shape — with full provenance and `.obrian` persistence.

It answers five practical questions:

1. How fast can each model process this recording?
2. How much memory does each model require?
3. What kind of output does each model produce?
4. How do the learned representations differ? _(optional, per-model)_
5. Can the experiment be reproduced later from the saved bundle?

It does **not** answer "which model is scientifically best" — see [Limitations](#limitations).

## Install

```bash
pip install "obrian[benchmark]"   # matplotlib + pandas + scikit-learn
# or in the repo:
cd packages/libs/obrian && uv sync --extra benchmark
```

Core benchmarking (`Benchmark`, `BenchmarkConfig`, save/load) needs **no** extra dependencies — only the plots, `summary_frame()` and PCA/UMAP views do. Jupyter is never required by the SDK itself.

## Architecture

`obrian.benchmark` is an orchestration layer over the existing SDK — it contains no model logic:

```
Benchmark ──► BrainRuntime.load/unload     (model lifecycle, owned by runtime)
         ──► inspect_compatibility        (pre-load gate, manifest-level)
         ──► ModelHandle.encode           (timed via perf_counter + CUDA sync)
         ──► process RSS sampling         (psutil → resource fallback)
         ──► BrainResult.output           (shape/dtype/category inspection)
```

Modules: `runner.py` (execution), `config.py` (typed settings), `measurements.py` (timing/memory/environment), `results.py` (result types + `.obrian` bundle), `visualization.py` (16:9 matplotlib figures), `exceptions.py` (`BenchmarkError` hierarchy, all under `OpenBrainError`).

## Usage

```python
import obrian
from obrian.benchmark import Benchmark, BenchmarkConfig

runtime = obrian.BrainRuntime()
recording = obrian.BrainRecording.from_file("data/eeg.edf")  # or from_array/from_mne

benchmark = Benchmark(
    runtime=runtime,
    recording=recording,
    models=["cbramod", "eegpt", "labram"],
    config=BenchmarkConfig(device="cpu", warmup_runs=1, measured_runs=3),
)
results = benchmark.run()
```

`Benchmark` accepts a `BrainRecording` or a path loadable via `BrainRecording.from_file`. `models` are registry ids run **sequentially, in the order given**. Datasets/batch benchmarking are out of scope by design — `ModelHandle.encode_batch` already covers bounded-memory batch inference; per-model latency is only meaningful for one fixed input.

### Configuration

| field | default | meaning |
| --- | --- | --- |
| `device` | `"auto"` | forwarded to `runtime.load` |
| `warmup_runs` | `1` | untimed-for-stats warm-up `encode` calls (still counted in `warmup_seconds`) |
| `measured_runs` | `3` | timed `encode` calls → latency samples |
| `execution` | `"sequential"` | only supported mode; parallel is not implemented |
| `retain_outputs` | `True` | keep last output arrays (needed for embedding views + full `.obrian` save) |
| `measure_memory` | `True` | process-RSS deltas around each model |
| `measure_latency` | `True` | `perf_counter` timing; CUDA streams are synchronized when applicable |
| `measure_load_time` | `True` | time `runtime.load` separately from inference |
| `random_seed` | `None` | recorded in config for reproducibility |
| `continue_on_error` | `True` | `False` aborts the run on first model failure |
| `strict_compatibility` | `False` | `True` also skips `unknown` compatibility |
| `inference_params` | `{}` | forwarded to every `encode` call |

### Compatibility gate

Before any weights load, each model gets `inspect_compatibility`:

| verdict | behaviour |
| --- | --- |
| `compatible` | runs |
| `requires_preprocessing` | **skipped** — `skip_reason` names the needed transform |
| `incompatible` | **skipped** |
| `unknown` | runs with a warning; `strict_compatibility=True` skips it |

The benchmark never silently preprocesses a recording. Transform explicitly (`recording.resample()`, `recording.select_channels()`, `recording.crop()`) and re-run — transformations are recorded in provenance either way.

### Measurements

- **Load time** — `runtime.load` duration, separate from inference.
- **Warm-up** — `warmup_runs` executions, reported as `warmup_seconds`, excluded from latency stats.
- **Latency** — per-run samples preserved; `LatencyStats` gives mean/median/std/min/max.
- **Memory** — process RSS delta (psutil when installed, else `resource.getrusage` peak watermark on Unix). Labelled with its method; unavailable platforms report `available=False`, never `0`. This is process-wide RSS, **not** an isolated per-model allocation, and GPU / unified-memory figures are never invented.
- **Output** — category is assigned only from keys the adapter produced (`embeddings`→embedding, `predictions`/`probs`/`logits`→prediction, `reconstruction`→reconstruction, else `other`), plus shape/dtype/NaN-Inf inspection.

### Failure handling & cancellation

Per-model try/except: failures land on `BenchmarkModelResult(status="error")` with `error_type`/`error`; earlier results are preserved and the experiment is marked `partial`. `continue_on_error=False` marks remaining models `skipped`. `benchmark.cancel()` (threading event) stops cleanly between models and between measured runs — remaining models are `cancelled`.

Ownership: the benchmark unloads a model **only if it loaded it** — a model you already had loaded stays loaded.

## Results

`BenchmarkResult` carries: experiment id, start/finish timestamps, effective config, recording brief + **content fingerprint** (SHA-256 over metadata + array bytes, ≤512 MiB), environment info (Python/OBrian/NumPy/torch versions, platform, CPU count), per-model results, status and warnings.

```python
results.summary()  # list[dict] — one factual row per model
results.summary_frame()  # pandas DataFrame (benchmark extra)
results.to_dict()  # full JSON-safe-ish projection
```

`summary()` columns: model, status, compatibility, device, load_s, median/mean/std latency, memory_bytes, output category/shape/dtype, error. There is deliberately **no composite score** — fastest ≠ best.

## Visualisations (16:9)

All figures default to a 16:9 canvas and return `matplotlib.Figure` objects:

```python
results.plot_latency()  # median ± std bars
results.plot_memory()  # RSS delta; 'n/a' for unmeasurable
results.plot_output_dimensions()  # last-dim size, coloured by category
results.plot_embeddings(method="pca")  # per-model independent projection
```

`plot_embeddings` requires retained embedding outputs with ≥3 rows per model (single-recording runs usually produce one vector → informative error). Each model is projected **independently** — embedding spaces are never merged. `method="umap"` needs `umap-learn`.

For sharing (slides, social):

```python
results.export_figures("figs", formats=("png", "svg"), dpi=150)
# → figs/benchmark_latency.png/.svg, benchmark_memory.*, benchmark_output_dimensions.*
#   (+ benchmark_embeddings_pca.* when usable embeddings exist)
```

## Persistence & reproducibility

`results.save("run.obrian")` writes a zip bundle (`benchmark.json` + `arrays.npz`) — the same convention as `BrainResult.save`: no pickle, `allow_pickle=False` on load, atomic tmp+rename write, `{"__array_ref__": …}` markers for array payloads. `BenchmarkResult.load()` restores everything, including retained outputs. `include_outputs=False` on save drops the arrays for a metadata-only bundle.

The bundle preserves: config, recording fingerprint, model identities + versions, per-model provenance (checkpoint revisions, device, timestamps), all raw latency samples, memory methods/limitations, warnings and errors.

## Notebooks

`examples/benchmark/` is a uv project (`obrian[benchmark]` + jupyter):

- `compare_eeg_models.ipynb` — CBraMod vs EEGPT vs LaBraM
- `compare_meg_models.ipynb` — MEGXL vs BBL (the only two MEG adapters)

Both fall back to clearly-labelled synthetic recordings when no data file is present; real results need `obrian pull <model>` plus a recording under `data/`. Notebooks are documentation — the test suite (`tests/unit/test_benchmark.py`) uses fake adapters and does not need weights.

## Limitations

- **Single recording only.** No dataset/batch benchmarking, no parallel execution, no streaming.
- **Memory is process RSS**, not per-model GPU memory; on macOS unified memory and CUDA MPS figures are not measurable — reported as unavailable.
- **Latency includes Python/adapter overhead** — it measures end-to-end `encode`, not pure kernel time.
- **Compatibility `unknown`** is common (most manifests lack a full `input` contract); the warning is recorded but inference still runs unless `strict_compatibility=True`.
- **Output categories are key-based heuristics**, not semantic claims.
- **Embedding comparison is visualisation only** — no similarity metrics, no scientific equivalence claims.
- Real-checkpoint benchmarking requires the `models`/`hf` extras and pulled weights; unit tests cover the engine with fake adapters.

## Troubleshooting

| symptom | fix |
| --- | --- |
| `ModelNotInstalledError` | `obrian pull <id>` |
| `requires_preprocessing` skip | apply the named transform explicitly, re-run |
| `BenchmarkError: ... matplotlib` | `pip install 'obrian[benchmark]'` |
| `BenchmarkError: ... scikit-learn` | same extra; or use `method="umap"` with `umap-learn` |
| CUDA OOM | `device="cpu"` — sequential ≠ memory-free |
| corrupt bundle | `BenchmarkResult.load` raises `BenchmarkError` with the zip/JSON cause |
