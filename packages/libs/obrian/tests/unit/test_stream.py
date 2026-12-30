"""LSL stream ingestion — real loopback: a pylsl outlet in a thread feeding
the reader, exactly how a lab machine and an acquisition PC interact."""

import threading
import time

import numpy as np
import pytest

from obrian.core.exceptions import ValidationError
from obrian.data.stream import open_lsl_reader, resolve_lsl_stream

pylsl = pytest.importorskip("pylsl")


@pytest.fixture
def outlet_stream():
    """Start a synthetic EEG outlet; yield its params; stop at teardown."""
    holders = {}

    def start(name="testeeg", type_="EEG", n_ch=4, srate=100.0, chunk=10, period=0.02):
        info = pylsl.StreamInfo(name, type_, n_ch, srate, pylsl.cf_float32, f"uid-{name}")
        outlet = pylsl.StreamOutlet(info)
        stop = threading.Event()

        def push():
            rng = np.random.default_rng(0)
            while not stop.is_set():
                outlet.push_chunk(rng.standard_normal((chunk, n_ch)).tolist())
                time.sleep(period)

        thread = threading.Thread(target=push, daemon=True)
        thread.start()
        holders["stop"] = stop
        holders["thread"] = thread
        return info

    yield start
    if "stop" in holders:
        holders["stop"].set()
        holders["thread"].join(timeout=2)


class TestResolution:
    def test_no_streams_visible_fails_loudly(self):
        with pytest.raises(ValidationError, match="No LSL stream"):
            resolve_lsl_stream(name="definitely-not-a-real-stream-xyz", timeout=1.0)

    def test_neither_name_nor_type_rejected(self):
        with pytest.raises(ValidationError, match="--name and/or --type"):
            resolve_lsl_stream(timeout=0.5)

    def test_resolve_by_name(self, outlet_stream):
        outlet_stream(name="targetstream")
        time.sleep(0.4)
        info = resolve_lsl_stream(name="targetstream", timeout=5.0)
        assert info.name() == "targetstream"

    def test_resolve_by_type(self, outlet_stream):
        outlet_stream(name="typedstream", type_="EEG")
        time.sleep(0.4)
        info = resolve_lsl_stream(type_="eeg", timeout=5.0)
        assert info.type() == "EEG"


class TestWindowing:
    def test_windows_cut_at_nominal_shape(self, outlet_stream):
        outlet_stream(name="wtest", n_ch=4, srate=100.0)
        time.sleep(0.3)
        reader = open_lsl_reader(name="wtest", type_=None, window_s=1.0, step_s=0.5)
        rec = reader.next_window(timeout_s=10.0)
        arr = np.asarray(rec.data)
        assert arr.shape == (4, 100)
        assert rec.modality == "eeg"
        assert rec.sampling_rate == pytest.approx(100.0)
        assert rec.source_format == "lsl-stream"
        assert rec.metadata["lsl_t1"] > rec.metadata["lsl_t0"]

    def test_step_overlap_retains_data(self, outlet_stream):
        outlet_stream(name="ovtest", n_ch=2, srate=100.0, chunk=5, period=0.01)
        time.sleep(0.3)
        reader = open_lsl_reader(name="ovtest", type_=None, window_s=0.5, step_s=0.25)
        rec1 = reader.next_window(timeout_s=10.0)
        rec2 = reader.next_window(timeout_s=10.0)
        # 50-sample window, 25-sample step: second half of w1 == first half of w2
        a1 = np.asarray(rec1.data)
        a2 = np.asarray(rec2.data)
        overlap = a1.shape[1] // 2
        if not reader._dropped_chunks:  # only comparable when nothing dropped
            assert np.allclose(a1[:, overlap:], a2[:, :overlap])

    def test_step_larger_than_window_rejected(self, outlet_stream):
        outlet_stream(name="steptest")
        time.sleep(0.3)
        reader_info = resolve_lsl_stream(name="steptest", timeout=5.0)
        inlet = pylsl.StreamInlet(reader_info)
        from obrian.data.stream import LSLWindowReader

        with pytest.raises(ValidationError, match="skip data"):
            LSLWindowReader(inlet=inlet, window_samples=50, step_samples=100, modality="eeg")

    def test_irregular_rate_stream_rejected(self):
        info = pylsl.StreamInfo("irreg", "EEG", 2, 0.0, pylsl.cf_float32, "uid-irreg")
        outlet = pylsl.StreamOutlet(info)  # noqa: F841 — keep alive
        time.sleep(0.4)
        with pytest.raises(ValidationError, match="irregular-rate"):
            open_lsl_reader(name="irreg", type_=None, window_s=1.0, step_s=0.5)

    def test_ieeg_stream_type_detected(self, outlet_stream):
        outlet_stream(name="seegtest", type_="sEEG")
        time.sleep(0.3)
        reader = open_lsl_reader(name="seegtest", type_=None, window_s=0.5, step_s=0.5)
        assert reader.modality == "ieeg"


class TestEmbeddingOutlet:
    def test_outlet_roundtrip_receives_embeddings(self):
        """Embeddings pushed on the outlet arrive at a second inlet with
        the source window's end timestamp — the alignment contract."""
        from obrian.data.stream import open_embedding_outlet

        outlet, name = open_embedding_outlet(
            model="testmodel", source_stream="testeeg", n_features=8
        )
        streams = pylsl.resolve_byprop("name", name, timeout=5.0)
        assert streams, "outlet not visible on the network"
        inlet = pylsl.StreamInlet(streams[0], max_buflen=10)
        # let the subscription handshake complete before pushing — a sample
        # pushed before the inlet connects is legitimately lost (LSL is
        # live streaming, not a message queue)
        emb = np.arange(8, dtype=np.float32) * 0.5
        # production streams push continuously — the handshake absorbs
        # initial samples, so push in a loop until one lands, exactly how
        # a live window loop behaves
        got = []
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not got:
            outlet.push_sample(emb.tolist(), timestamp=42.5)
            sample, ts = inlet.pull_sample(timeout=1.0)
            if sample is not None:
                got.append((sample, ts))
            time.sleep(0.2)
        match = [s for s, t in got if t == pytest.approx(42.5)]
        assert match, f"no sample with source-window timestamp arrived: {got}"
        assert np.allclose(match[0], emb)
        info = inlet.info()
        assert info.type() == "Embeddings"
        assert info.channel_count() == 8
        assert info.nominal_srate() == 0.0  # irregular — never faked

    def test_outlet_default_name_includes_model(self):
        from obrian.data.stream import open_embedding_outlet

        outlet, name = open_embedding_outlet(model="brainnet", source_stream="x", n_features=4)
        assert name == "obrian-brainnet-embeddings"

    def test_outlet_zero_features_rejected(self):
        from obrian.data.stream import open_embedding_outlet

        with pytest.raises(ValidationError, match="positive feature count"):
            open_embedding_outlet(model="m", source_stream="x", n_features=0)

    def test_flatten_embedding_row_major(self):
        from obrian.data.stream import flatten_embedding

        arr = np.arange(6, dtype=np.float32).reshape(2, 3)
        flat = flatten_embedding(arr)
        assert flat.shape == (6,)
        assert flat.dtype == np.float32
        assert list(flat) == [0, 1, 2, 3, 4, 5]

    def test_flatten_empty_rejected(self):
        from obrian.data.stream import flatten_embedding

        with pytest.raises(ValidationError, match="empty embedding"):
            flatten_embedding(np.zeros((0, 4), dtype=np.float32))


class TestMissingPylsl:
    """ImportError guards — pylsl absent must produce the install hint,
    never a raw ImportError traceback."""

    @pytest.fixture
    def no_pylsl(self, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "pylsl", None)
        yield

    def test_resolve_guard(self, no_pylsl):
        with pytest.raises(ValidationError, match="pylsl"):
            resolve_lsl_stream(name="x")

    def test_open_reader_guard(self, no_pylsl):
        from obrian.data.stream import open_lsl_reader

        with pytest.raises(ValidationError, match="pylsl"):
            open_lsl_reader(name="x", type_=None, window_s=1.0, step_s=0.5)

    def test_outlet_guard(self, no_pylsl):
        from obrian.data.stream import open_embedding_outlet

        with pytest.raises(ValidationError, match="pylsl"):
            open_embedding_outlet(model="m", source_stream="x", n_features=4)
