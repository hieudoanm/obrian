"""Live LSL (Lab Streaming Layer) stream ingestion.

Unlike file ingestion, streaming never re-reads: windows are cut from the
live buffer and handed to the adapter as array-backed recordings. The
reader never fabricates samples — if inference falls behind real time,
pulled chunks still carry every sample LSL delivered and the lag is
reported honestly in metadata.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from obrian.core.exceptions import ValidationError
from obrian.data.recording import BrainRecording

_TYPE_TO_MODALITY = {
    "eeg": "eeg",
    "meg": "meg",
    "ieeg": "ieeg",
    "seeg": "ieeg",
    "ecog": "ieeg",
    "fnirs": "fnirs",
    "nirs": "fnirs",
}


def resolve_lsl_stream(
    name: str | None = None,
    type_: str | None = None,
    timeout: float = 10.0,
):
    """Resolve exactly one LSL stream by name and/or type.

    Multiple matches or no match are both hard failures — guessing which
    stream the user means is never acceptable for live brain data.
    """
    try:
        import pylsl
    except ImportError as e:
        from obrian.core.release import install_hint

        raise ValidationError(f"LSL streaming requires pylsl. {install_hint('lsl')}") from e
    if not name and not type_:
        raise ValidationError("Pass a stream --name and/or --type to resolve.")
    kwargs = {}
    if name:
        kwargs["name"] = name
    if type_:
        kwargs["type"] = type_
    streams = pylsl.resolve_streams(wait_time=timeout)
    matches = [
        s
        for s in streams
        if (not name or s.name() == name) and (not type_ or s.type().lower() == type_.lower())
    ]
    if not matches:
        available = [f"{s.name()} (type {s.type()})" for s in streams]
        raise ValidationError(
            f"No LSL stream matching {kwargs} within {timeout}s. "
            f"Streams visible on the network: {available or 'none'}."
        )
    if len(matches) > 1:
        desc = [f"{s.name()} (type {s.type()}, {s.channel_count()} ch)" for s in matches]
        raise ValidationError(
            f"Multiple LSL streams match {kwargs}: {desc}. Narrow the query — "
            "streaming never guesses."
        )
    return matches[0]


@dataclass
class LSLWindowReader:
    """Cut fixed windows out of a live LSL inlet.

    ``window_samples`` at ``step_samples`` stride; the buffer keeps exactly
    what back-to-back windows need, never the whole session.
    """

    inlet: object
    window_samples: int
    step_samples: int
    modality: str
    _buf: object = None
    _buf_times: object = None
    _dropped_chunks: int = field(default=0, init=False)
    _windows_emitted: int = field(default=0, init=False)

    def __post_init__(self):
        import numpy as np

        if self.window_samples <= 0 or self.step_samples <= 0:
            raise ValidationError("window and step must be positive sample counts.")
        if self.step_samples > self.window_samples:
            raise ValidationError(
                "step larger than window would skip data — gaps are never silent."
            )
        self._buf = np.zeros((0, self.channel_count))
        self._buf_times = np.zeros(0)

    @property
    def channel_count(self) -> int:
        return int(self.inlet.info().channel_count())

    @property
    def sampling_rate(self) -> float:
        return float(self.inlet.info().nominal_srate())

    def channel_names(self) -> list[str]:
        try:
            chs = self.inlet.info().desc().child("channels").child("channel")
            names = []
            ch = chs
            for _ in range(self.channel_count):
                names.append(ch.child_value("label") or "")
                ch = ch.next_sibling()
            if len(names) == self.channel_count and all(names):
                return names
        except Exception:
            pass
        return [f"ch{i}" for i in range(self.channel_count)]

    def fill(self, timeout: float = 0.2) -> int:
        """Pull one chunk into the buffer; returns samples added."""
        import numpy as np

        try:
            chunk, timestamps = self.inlet.pull_chunk(timeout=timeout, max_samples=4096)
        except Exception as e:
            raise ValidationError(f"LSL pull failed: {e}") from e
        if not timestamps:
            return 0
        arr = np.asarray(chunk, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, self.channel_count)
        self._buf = np.concatenate([self._buf, arr], axis=0)
        self._buf_times = np.concatenate([self._buf_times, np.asarray(timestamps, dtype=float)])
        return arr.shape[0]

    def next_window(self, timeout_s: float = 30.0) -> BrainRecording:
        """Block until one full window is buffered; cut and return it.

        After cutting, ``step_samples`` are consumed — overlap is retained
        in the buffer. If the buffer runs ahead of consumption (inference
        slower than acquisition), the excess is dropped *explicitly* and
        counted — never silently.
        """
        import numpy as np

        deadline = time.monotonic() + timeout_s
        while self._buf.shape[0] < self.window_samples:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValidationError(
                    f"Timed out waiting for {self.window_samples} samples "
                    f"(buffered {self._buf.shape[0]}). Is the stream producing?"
                )
            self.fill(timeout=min(0.5, remaining))
        window = self._buf[: self.window_samples].T  # (channels, samples)
        t0 = float(self._buf_times[0])
        t1 = float(self._buf_times[self.window_samples - 1])
        consume = self.step_samples
        # if we are more than one window behind, drop the backlog explicitly
        backlog = self._buf.shape[0] - consume - self.window_samples
        dropped = 0
        if backlog > self.window_samples:
            dropped = backlog - self.window_samples
            consume += dropped
            self._dropped_chunks += dropped
        self._buf = self._buf[consume:]
        self._buf_times = self._buf_times[consume:]
        self._windows_emitted += 1

        metadata = {
            "stream_name": self.inlet.info().name(),
            "window_index": self._windows_emitted - 1,
            "lsl_t0": t0,
            "lsl_t1": t1,
            "span_s": round(t1 - t0, 6),
        }
        if dropped:
            metadata["samples_dropped_this_window"] = dropped
        if self._dropped_chunks:
            metadata["samples_dropped_total"] = self._dropped_chunks
        return BrainRecording(
            data=np.ascontiguousarray(window),
            modality=self.modality,
            sampling_rate=self.sampling_rate or None,
            channel_names=self.channel_names(),
            source_format="lsl-stream",
            metadata=metadata,
        )


def open_lsl_reader(
    name: str | None,
    type_: str | None,
    window_s: float,
    step_s: float,
    modality: str | None = None,
    resolve_timeout: float = 10.0,
) -> LSLWindowReader:
    """Resolve a stream and build a window reader with second-based sizing."""
    try:
        import pylsl  # noqa: F401
    except ImportError as e:
        from obrian.core.release import install_hint

        raise ValidationError(f"LSL streaming requires pylsl. {install_hint('lsl')}") from e
    info = resolve_lsl_stream(name=name, type_=type_, timeout=resolve_timeout)
    inlet = pylsl.StreamInlet(info, max_buflen=360)
    srate = float(info.nominal_srate())
    if srate <= 0:
        raise ValidationError(
            f"Stream '{info.name()}' reports nominal_srate={srate} — irregular-rate "
            "streams cannot be windowed honestly. Windowed inference needs a "
            "fixed-rate physiological stream."
        )
    stream_type = info.type().lower()
    detected = _TYPE_TO_MODALITY.get(stream_type, "eeg")
    if modality is not None and modality != detected:
        raise ValidationError(
            f"Modality override '{modality}' conflicts with the stream type "
            f"'{info.type()}' ('{detected}')."
        )
    window_samples = max(1, round(window_s * srate))
    step_samples = max(1, round(step_s * srate))
    return LSLWindowReader(
        inlet=inlet,
        window_samples=window_samples,
        step_samples=step_samples,
        modality=modality or detected,
    )


def open_embedding_outlet(
    model: str,
    source_stream: str,
    n_features: int,
    outlet_name: str | None = None,
):
    """Create an LSL outlet publishing per-window embeddings.

    The outlet has ``n_features`` channels, *irregular* nominal rate (0) —
    embeddings arrive once per window, not at a fixed physiological rate —
    and each sample is timestamped with the source window's end time, so
    downstream consumers can align embeddings with the raw stream.

    Returns ``(outlet, name)``. Channel labels are ``emb0..embN`` and the
    stream desc carries the producing model + source stream name.
    """
    try:
        import pylsl
    except ImportError as e:
        from obrian.core.release import install_hint

        raise ValidationError(f"LSL streaming requires pylsl. {install_hint('lsl')}") from e
    if n_features <= 0:
        raise ValidationError("embedding outlet needs a positive feature count.")
    name = outlet_name or f"obrian-{model}-embeddings"
    info = pylsl.StreamInfo(
        name=name,
        type="Embeddings",
        channel_count=n_features,
        nominal_srate=0.0,  # irregular — one sample per window, honestly
        channel_format=pylsl.cf_float32,
        source_id=f"obrian:{model}",
    )
    desc = info.desc()
    desc.append_child_value("model", model)
    desc.append_child_value("source_stream", source_stream)
    desc.append_child_value("producer", "obrian")
    chs = desc.append_child("channels")
    for i in range(n_features):
        chs.append_child("channel").append_child_value("label", f"emb{i}")
    return pylsl.StreamOutlet(info), name


def flatten_embedding(arr) -> object:
    """Flatten a window embedding to a 1-D float32 vector for LSL push.

    Multi-dimensional outputs (tokens × dims) flatten in row-major order —
    the *shape* is constant across windows for a fixed model+window config,
    so the flat vector indexes are stable. The outlet creation window fixes
    the feature count; a later shape change is an error, never silent.
    """
    import numpy as np

    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    if flat.size == 0:
        raise ValidationError("model returned an empty embedding — nothing to publish.")
    return flat
