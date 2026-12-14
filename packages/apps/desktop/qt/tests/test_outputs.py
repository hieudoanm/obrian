"""Tests for core.outputs — allocation policies and atomic writes."""

from __future__ import annotations

import os

import numpy as np
import pytest

from obrian_desktop.core.outputs import (
    OutputExistsError,
    allocate_pair,
    allocate_path,
    atomic_save_npy,
    atomic_write_text,
    remove_outputs,
    safe_name,
)


def test_allocate_versioning(tmp_path):
    d = tmp_path / "out"
    p1 = allocate_path(d, "rec", ".npy")
    p1.write_bytes(b"x")
    p2 = allocate_path(d, "rec", ".npy")
    p2.write_bytes(b"y")
    p3 = allocate_path(d, "rec", ".npy")
    assert p1.name == "rec.npy"
    assert p2.name == "rec_v2.npy"
    assert p3.name == "rec_v3.npy"
    # pre-versioned stems collapse onto the clean base: rec_v2 → next free _vN
    p4 = allocate_path(d, "rec_v2", ".npy")
    p4.write_bytes(b"z")
    p5 = allocate_path(d, "rec_v2", ".npy")
    assert p4.name == "rec_v3.npy" and p5.name == "rec_v4.npy"


def test_allocate_fail_and_replace(tmp_path):
    d = tmp_path / "out"
    p = allocate_path(d, "a", ".npy", policy="fail")
    p.write_bytes(b"1")
    with pytest.raises(OutputExistsError):
        allocate_path(d, "a", ".npy", policy="fail")
    same = allocate_path(d, "a", ".npy", policy="replace")
    assert same == p
    with pytest.raises(ValueError):
        allocate_path(d, "a", ".npy", policy="bogus")


def test_same_stem_different_dirs(tmp_path):
    """Two recordings named 'a.npy' in different folders get distinct outputs."""
    d1, d2 = tmp_path / "one", tmp_path / "two"
    src1 = d1 / "sub-01" / "a.npy"
    src2 = d2 / "sub-02" / "a.npy"
    for s in (src1, src2):
        s.parent.mkdir(parents=True)
        np.save(s, np.zeros((2, 8), dtype=np.float32))
    # simulate what the workbench does: stem + entry id differentiate
    out = tmp_path / "deriv"
    p1 = allocate_path(out, "a-aaa11111_preprocessed", ".npy")
    p2 = allocate_path(out, "a-bbb22222_preprocessed", ".npy")
    assert p1 != p2 and not p1.exists() and not p2.exists()


def test_atomic_writes_and_no_tmp_leftovers(tmp_path):
    target = tmp_path / "sub" / "file.txt"
    atomic_write_text(target, "hello")
    assert target.read_text() == "hello"
    assert not list(tmp_path.rglob("*.tmp*"))
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    npy = atomic_save_npy(tmp_path / "arr.dat", arr)
    assert npy.suffix == ".npy" and npy.name == "arr.npy"
    assert np.load(npy).shape == (2, 3)


def test_atomic_write_failure_leaves_no_final(tmp_path, monkeypatch):
    import pathlib

    target = tmp_path / "bad.txt"
    monkeypatch.setattr(
        pathlib.Path,
        "write_bytes",
        lambda self, d: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(OSError):
        atomic_write_text(target, "data")
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_allocate_pair_shared_version(tmp_path):
    primary, sidecar = allocate_pair(tmp_path, "m", ".obrian", sidecar_suffix=".json")
    assert primary.name == "m.obrian"
    assert sidecar.name == "m.obrian.json"
    primary.write_bytes(b"bundle")
    p2, s2 = allocate_pair(tmp_path, "m", ".obrian", sidecar_suffix=".json")
    assert p2.name == "m_v2.obrian" and s2.name == "m_v2.obrian.json"


def test_remove_outputs_and_safe_name():
    assert safe_name("a/b:c*d") == "a-b-c-d"
    assert safe_name("   ") == "output"
    p = "/tmp/nonexistent-obrian-test/x.bin"
    remove_outputs(p, "/tmp/also-missing")
    assert not os.path.exists(p)
