"""Live LSL streaming machinery — scan, worker loop, latency stats.

No Qt here: the worker loop runs on a plain thread and reports through a
``queue.Queue``; the controller polls it on the GUI thread. All LSL/model
access goes through the injected reader/handle factories so tests never
touch a network or a model.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from queue import Queue
from typing import Any

# max rows kept for the rolling canvas — bounded memory, never the whole session
MAX_TRAIL_WINDOWS = 30


def scan_lsl_streams(timeout: float = 2.0) -> list[dict[str, Any]]:
    """List LSL streams visible on the network.

    Returns ``[{name, type, channels, srate, source_id}]`` — empty list when
    none are visible (a valid state: maybe nothing is streaming). Import
    failure raises so the UI can show the install hint.
    """
    import pylsl

    out = []
    for s in pylsl.resolve_streams(wait_time=timeout):
        out.append(
            {
                "name": s.name(),
                "type": s.type(),
                "channels": int(s.channel_count()),
                "srate": float(s.nominal_srate()),
                "source_id": s.source_id(),
                "hostname": s.hostname(),
            }
        )
    return out


@dataclass
class LatencyStats:
    """Encode-latency honesty accumulator — same contract as the CLI."""

    step_s: float
    latencies: list[float] = field(default_factory=list)

    def add(self, seconds: float) -> None:
        self.latencies.append(seconds)

    @property
    def mean(self) -> float:
        return sum(self.latencies) / len(self.latencies) if self.latencies else 0.0

    @property
    def maximum(self) -> float:
        return max(self.latencies) if self.latencies else 0.0

    @property
    def ratio(self) -> float:
        """Mean encode time / stride — >1.0 means falling behind real time."""
        return self.mean / self.step_s if self.step_s else 0.0

    @property
    def keeping_up(self) -> bool:
        return self.ratio < 1.0

    def summary(self) -> dict[str, Any]:
        return {
            "mean_s": round(self.mean, 3),
            "max_s": round(self.maximum, 3),
            "step_s": self.step_s,
            "ratio": round(self.ratio, 2),
            "keeping_up": self.keeping_up,
            "n_windows": len(self.latencies),
        }


def live_worker(
    reader: Any,
    encode: Any,
    out: Queue,
    stop: threading.Event,
    step_s: float,
    trail_windows: int = MAX_TRAIL_WINDOWS,
) -> None:
    """Pull windows and encode them until ``stop`` is set or input ends.

    Emits dicts on ``out``: ``{"kind": "window", ...}`` per encoded window
    and a terminal ``{"kind": "done"|"error", ...}``. Never raises — the
    loop's failures are data, since the GUI must show them, not crash.
    """
    stats = LatencyStats(step_s=step_s)
    n = 0
    try:
        while not stop.is_set():
            try:
                rec = reader.next_window(timeout_s=5.0)
            except Exception as e:
                # timeouts while stopping are normal shutdown, not errors
                if stop.is_set():
                    break
                out.put({"kind": "error", "error": f"{type(e).__name__}: {e}", "fatal": True})
                return
            t0 = time.monotonic()
            try:
                result = encode(rec)
            except Exception as e:
                out.put({"kind": "error", "error": f"{type(e).__name__}: {e}", "fatal": True})
                return
            stats.add(time.monotonic() - t0)
            n += 1
            emb = _embedding_of(result)
            out.put(
                {
                    "kind": "window",
                    "index": n,
                    "lsl_t0": rec.metadata.get("lsl_t0"),
                    "lsl_t1": rec.metadata.get("lsl_t1"),
                    "embedding_dim": int(emb.size) if emb is not None else 0,
                    "embedding_preview": emb[:8].tolist() if emb is not None else [],
                    "dropped": rec.metadata.get("samples_dropped_this_window", 0),
                    "channels": list(rec.channel_names or []),
                    "sfreq": rec.sampling_rate,
                    "signal": _decimate(rec.data, trail_windows),
                    "latency": stats.summary(),
                }
            )
    finally:
        out.put({"kind": "done", "n_windows": n, "latency": stats.summary()})


def _embedding_of(result: Any):
    import numpy as np

    output = result.get("output") if isinstance(result, dict) else result
    if isinstance(output, dict):
        for key in ("embeddings", "features", "output", "embedding"):
            if key in output:
                output = output[key]
                break
    try:
        return np.asarray(output, dtype=np.float32).reshape(-1)
    except Exception:
        return None


def _decimate(data: Any, max_points: int = 2000) -> list[list[float]]:
    """Bounded (channels, points) rows for the rolling canvas — float32 lists."""
    import numpy as np

    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 2:
        return []
    n = arr.shape[1]
    step = max(1, n // max_points)
    return arr[:, ::step].tolist()
