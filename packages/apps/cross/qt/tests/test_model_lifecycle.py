"""Model lifecycle — user pins and task leases must not steal ownership."""

from __future__ import annotations

import pytest

from obrian_desktop.core.model_lifecycle import ModelLifecycle


class _Handle:
    """Emulates ModelHandle: enter/exit refcount, last release unloads."""

    def __init__(self, sdk, mid):
        self.sdk = sdk
        self.mid = mid

    def __enter__(self):
        self.sdk.counts[self.mid] = self.sdk.counts.get(self.mid, 0) + 1
        return self

    def __exit__(self, *exc):
        n = self.sdk.counts.get(self.mid, 1) - 1
        if n > 0:
            self.sdk.counts[self.mid] = n
        else:
            self.sdk.counts.pop(self.mid, None)
            self.sdk.loaded.pop(self.mid, None)
            self.sdk.unloaded.append(self.mid)


class _Runtime:
    def __init__(self):
        self.loaded: dict[str, _Handle] = {}
        self.unloaded: list[str] = []
        self.counts: dict[str, int] = {}

    def load(self, mid, device="auto"):
        if mid not in self.loaded:
            self.loaded[mid] = _Handle(self, mid)
        return self.loaded[mid]

    def unload(self, mid):
        self.unloaded.append(mid)
        self.loaded.pop(mid, None)
        self.counts.pop(mid, None)

    def loaded_ids(self):
        return sorted(self.loaded)

    def close(self):
        for mid in list(self.loaded):
            self.unload(mid)


class _SDK:
    def __init__(self):
        self.runtime = _Runtime()

    def load(self, mid, device="auto"):
        return self.runtime.load(mid, device)

    def unload(self, mid):
        self.runtime.unload(mid)

    def loaded_ids(self):
        return self.runtime.loaded_ids()


def _lc():
    sdk = _SDK()
    return ModelLifecycle(sdk), sdk


def test_task_lease_unloads_model_it_loaded():
    lc, sdk = _lc()
    with lc.lease("m1"):
        assert "m1" in sdk.loaded_ids()
    assert sdk.runtime.unloaded == ["m1"]
    assert sdk.loaded_ids() == []


def test_user_pin_survives_task_lease():
    lc, sdk = _lc()
    lc.load_for_user("m1")
    with lc.lease("m1"):
        pass  # task acquires and releases its own reference
    # pin still held → model stays loaded
    assert "m1" in sdk.loaded_ids()
    assert sdk.runtime.unloaded == []
    lc.unload_for_user("m1")
    assert sdk.runtime.unloaded == ["m1"]


def test_unload_while_lease_active_waits_for_lease():
    lc, sdk = _lc()
    lc.load_for_user("m1")
    lease = lc.lease("m1")
    lease.__enter__()
    lc.unload_for_user("m1")  # releases pin only
    assert "m1" in sdk.loaded_ids()  # lease still holds a reference
    lease.__exit__(None, None, None)
    assert sdk.runtime.unloaded == ["m1"]


def test_two_concurrent_leases_same_model_load_once():
    lc, sdk = _lc()
    l1 = lc.lease("m1")
    l2 = lc.lease("m1")
    h1 = l1.__enter__()
    h2 = l2.__enter__()
    assert h1 is h2
    l1.__exit__(None, None, None)
    assert "m1" in sdk.loaded_ids()  # second lease still active
    l2.__exit__(None, None, None)
    assert sdk.runtime.unloaded == ["m1"]


def test_load_failure_propagates_and_leaves_nothing():
    lc, sdk = _lc()

    def boom(mid, device="auto"):
        raise RuntimeError("no weights")

    sdk.load = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        with lc.lease("m1"):
            pass
    assert sdk.loaded_ids() == []
    assert sdk.runtime.unloaded == []


def test_shutdown_releases_pins_and_closes_runtime():
    lc, sdk = _lc()
    lc.load_for_user("m1")
    lc.load_for_user("m2")
    lc.shutdown()
    assert sdk.loaded_ids() == []
    assert sorted(sdk.runtime.unloaded) == ["m1", "m2"]


def test_unload_for_user_unknown_model_is_noop():
    lc, sdk = _lc()
    lc.unload_for_user("ghost")  # not pinned, not loaded → no error
    assert sdk.runtime.unloaded == []
