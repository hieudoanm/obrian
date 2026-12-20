"""Adapter resolution errors are structured, not generic import crashes."""

import pytest

from obrian.core.exceptions import AdapterImportError, AdapterMetadataError
from obrian.models.loader import import_adapter_class, load_adapter
from obrian.models.manifest import ModelManifest


def _manifest(module: str | None = None, cls: str | None = None) -> ModelManifest:
    adapter: dict[str, str] = {}
    if module is not None:
        adapter["module"] = module
    if cls is not None:
        adapter["class"] = cls
    return ModelManifest(id="fake", name="Fake", adapter=adapter)


def test_missing_adapter_mapping_is_metadata_error():
    with pytest.raises(AdapterMetadataError, match="no adapter configured"):
        import_adapter_class(_manifest())


def test_missing_module_is_import_failure_with_module_name():
    with pytest.raises(AdapterImportError) as excinfo:
        import_adapter_class(_manifest(module="definitely_not_a_real_module", cls="Adapter"))
    assert excinfo.value.missing_module == "definitely_not_a_real_module"


def test_missing_class_is_metadata_error():
    with pytest.raises(AdapterMetadataError, match="has no class 'Nope'"):
        import_adapter_class(_manifest(module="obrian.models.loader", cls="Nope"))


def test_non_class_target_is_metadata_error():
    with pytest.raises(AdapterMetadataError, match="is not a class"):
        import_adapter_class(_manifest(module="obrian.core.release", cls="PACKAGE_NAME"))


def test_load_adapter_constructs_and_attaches_manifest():
    from obrian.models.base import BaseModelAdapter

    manifest = _manifest(module="obrian.models.adapters.biot.adapter", cls="BiotAdapter")
    adapter = load_adapter(manifest)

    assert isinstance(adapter, BaseModelAdapter)
    assert adapter.manifest is manifest
