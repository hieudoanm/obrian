"""Central model lifecycle — user pins and task leases over SDK refcounting.

``BrainRuntime`` already refcounts ``ModelHandle`` context managers:
``handle.__enter__`` acquires, ``__exit__`` releases, and the last release
unloads the adapter. This module adds the desktop-side ownership contract:

- ``load_for_user`` pins a model so inference tasks can never unload it —
  the user's explicit load survives batch tasks finishing.
- ``lease`` is what inference tasks use: it acquires the shared handle and
  releases only its own reference. A model loaded solely for a task is
  unloaded when the task ends; a user-pinned model stays loaded.
- ``ModelHandle._encode_lock`` serialises ``encode`` calls, so concurrent
  tasks sharing a model queue rather than race.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from obrian_desktop.core.sdk import DesktopSDK


class ModelLifecycle:
    """Tracks which models the *user* loaded so tasks never steal them."""

    def __init__(self, sdk: DesktopSDK) -> None:
        self._sdk = sdk
        self._pin_handles: dict[str, Any] = {}

    # -- user-facing load/unload ------------------------------------------------

    def load_for_user(self, model_id: str, device: str = "auto") -> Any:
        """Load and pin ``model_id`` until ``unload_for_user``/shutdown."""
        handle = self._sdk.load(model_id, device=device)
        if model_id not in self._pin_handles:
            handle.__enter__()  # pin: refcount floor of 1 while user-loaded
        self._pin_handles[model_id] = handle
        return handle

    def unload_for_user(self, model_id: str) -> None:
        """Release the user's pin; the model unloads once leases drain."""
        handle = self._pin_handles.pop(model_id, None)
        if handle is not None:
            handle.__exit__(None, None, None)
        elif model_id in self._sdk.loaded_ids():
            # Loaded before this manager existed (e.g. restored state) —
            # no pin held, safe to drop directly.
            self._sdk.unload(model_id)

    def is_user_loaded(self, model_id: str) -> bool:
        return model_id in self._pin_handles

    # -- task leases -------------------------------------------------------------

    @contextmanager
    def lease(self, model_id: str, device: str = "auto") -> Iterator[Any]:
        """Acquire ``model_id`` for the duration of a task.

        Reuses an already-loaded handle (user-pinned or another task's), so
        a batch loads the model once. On exit only this lease's reference
        is released — the model unloads iff nothing else holds it.
        """
        handle = self._sdk.load(model_id, device=device)
        handle.__enter__()
        try:
            yield handle
        finally:
            handle.__exit__(None, None, None)

    # -- shutdown -----------------------------------------------------------------

    def shutdown(self) -> None:
        """Release every user pin, then unload whatever remains.

        Task leases release themselves in their own ``finally`` blocks;
        ``runtime.close`` waits out in-flight ``encode`` calls via each
        handle's ``_encode_lock`` before freeing weights.
        """
        for model_id in list(self._pin_handles):
            try:
                self.unload_for_user(model_id)
            except Exception:
                pass
        try:
            self._sdk.runtime.close()
        except Exception:
            pass
