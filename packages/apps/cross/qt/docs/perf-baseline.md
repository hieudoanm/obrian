# Performance baseline (measured, Apple Silicon, Python 3.15, numpy/scipy)

Bounded-memory validation lives in `tests/test_perf.py` — assertions are on
_bounds_ (no full materialisation, bounded caches), not wall-clock thresholds.

| Workload            | Input                                 | Duration                                  | Peak memory                          | Notes                                             |
| ------------------- | ------------------------------------- | ----------------------------------------- | ------------------------------------ | ------------------------------------------------- |
| NIfTI slice reads   | 96×96×48×40 f32 (~71 MB .nii.gz)      | ~133 ms/slice (cold-ish cache, 80 slices) | < 50 % of volume (tracemalloc bound) | per-slab `dataobj` reads; bounded LRU slice cache |
| Signal preview      | 32 ch × 1 M samples f32 .npy (128 MB) | ~41 ms                                    | 0.32 MB output                       | mmap + column decimation, ≤24 ch / ≤4000 pts      |
| Band-pass (SOS-IIR) | 32 ch × 200 k @ 250 Hz (26 MB)        | ~0.14 s                                   | ~205 MB                              | array + ~4 float64 `sosfiltfilt` work copies      |
| Band-pass           | 128 ch × 500 k (256 MB)               | ~2.05 s                                   | ~2.0 GB                              | same factor — memory estimate now accounts for it |
| Sequential batch    | 10 × 8 ch × 20 k                      | per-item ~ms                              | bounded (no accumulation)            | `test_batch_item_count_bounded_memory`            |

The preprocessing memory estimate (`core/memory.py`) counts the array plus ~4
float64 work copies to match measured `sosfiltfilt` peak behaviour.
