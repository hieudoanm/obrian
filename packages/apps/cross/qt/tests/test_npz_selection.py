"""Npz array selection, inventory and sidecar disambiguation."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


class TestNpzSelection:
    def test_inventory_reports_all_arrays(self, tmp_path):
        path = tmp_path / "multi.npz"
        np.savez(path, signal=np.zeros((2, 100)), noise=np.ones((3, 50)))
        from obrian_desktop.core.npz import npz_inventory

        inv = npz_inventory(path)
        assert inv["signal"] == ((2, 100), "float64")
        assert inv["noise"] == ((3, 50), "float64")

    def test_explicit_key_selects(self, tmp_path):
        path = tmp_path / "multi.npz"
        np.savez(path, signal=np.zeros((2, 10)), other=np.ones((2, 10)))
        from obrian_desktop.core.npz import select_array

        arr = select_array(path, key="signal")
        assert arr.shape == (2, 10)
        assert np.allclose(arr, 0)

    def test_missing_key_listed(self, tmp_path):
        path = tmp_path / "multi.npz"
        np.savez(path, a=np.zeros(3), b=np.zeros(3))
        from obrian_desktop.core.npz import select_array

        with pytest.raises(ValueError, match="not found"):
            select_array(path, key="nope")

    def test_single_array_unambiguous(self, tmp_path):
        path = tmp_path / "one.npz"
        np.savez(path, only=np.zeros((2, 5)))
        from obrian_desktop.core.npz import select_array

        assert select_array(path).shape == (2, 5)

    def test_multi_array_ambiguous_lists_inventory(self, tmp_path):
        path = tmp_path / "multi.npz"
        np.savez(path, a=np.zeros((2, 5)), b=np.ones((3, 4)))
        from obrian_desktop.core.npz import AmbiguousArrayError, select_array

        with pytest.raises(AmbiguousArrayError, match="2 arrays"):
            select_array(path)

    def test_sidecar_key_disambiguates(self, tmp_path):
        path = tmp_path / "multi.npz"
        np.savez(path, signal=np.zeros((2, 5)), noise=np.ones((2, 5)))
        path.with_suffix(".npz.json").write_text(json.dumps({"array": "signal"}))
        from obrian_desktop.core.npz import select_array

        arr = select_array(path)
        assert np.allclose(arr, 0)

    def test_array_meta_for_multi(self, tmp_path):
        path = tmp_path / "multi.npz"
        np.savez(path, a=np.zeros((2, 5)))
        from obrian_desktop.core.npz import array_meta

        meta = array_meta(path)
        assert meta["arrays"]["a"]["shape"] == [2, 5]

    def test_array_meta_empty_for_npy(self, tmp_path):
        path = tmp_path / "one.npy"
        np.save(path, np.zeros(3))
        from obrian_desktop.core.npz import array_meta

        assert array_meta(path) == {}
