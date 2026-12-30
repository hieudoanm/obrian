"""Result-bundle loading, array extraction and benchmark figures."""

from __future__ import annotations

import zipfile

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


class TestBundles:
    def test_result_arrays_extracts_ndarrays(self):
        from obrian_desktop.core.bundles import result_arrays

        result = type(
            "R",
            (),
            {"output": {"embeddings": np.zeros((2, 3)), "label": "not-array"}},
        )()
        arrays = result_arrays(result)
        assert list(arrays) == ["embeddings"]
        assert arrays["embeddings"].shape == (2, 3)

    def test_result_arrays_bare_array_output(self):
        from obrian_desktop.core.bundles import result_arrays

        result = type("R", (), {"output": np.zeros(4)})()
        arrays = result_arrays(result)
        assert arrays["output"].shape == (4,)

    def test_load_bundle_invalid_raises(self, tmp_path):
        from obrian_desktop.core.bundles import load_bundle

        bad = tmp_path / "bad.obrian"
        with zipfile.ZipFile(bad, "w") as zf:
            zf.writestr("random.txt", "x")
        with pytest.raises(Exception, match="Invalid"):
            load_bundle(bad)


class TestBundleFigures:
    def test_benchmark_figures_empty(self):
        from obrian_desktop.core.bundles import benchmark_figures

        result = type("R", (), {"output": {}})()
        assert benchmark_figures(result) == []

    def test_load_bundle_missing_keys(self, tmp_path):
        from obrian_desktop.core.bundles import load_bundle

        z = tmp_path / "bad.obrian"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("whatever.txt", "x")
        with pytest.raises(Exception, match="Invalid"):
            load_bundle(z)
