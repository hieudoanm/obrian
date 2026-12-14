"""Benchmark task registry: named downstream evaluations over real datasets.

A :class:`BenchTask` yields labelled :class:`BenchSample`\\ s — one
``BrainRecording`` + integer label + subject id per trial. Tasks are
modality-scoped; dataset loaders import their heavy dependencies lazily so
the registry stays importable without the ``benchmark``/dataset extras.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from obrian.data.recording import BrainRecording


@dataclass(frozen=True)
class BenchSample:
    """One labelled trial for probe evaluation."""

    recording: BrainRecording
    label: int
    subject: str


@dataclass(frozen=True)
class BenchTask:
    """A named downstream task: dataset + label space + modality."""

    id: str
    modality: str
    description: str
    n_classes: int
    class_names: tuple[str, ...]
    loader: Callable[[], tuple[list[BenchSample], list[str]]]
    # minimum samples per class required for a stable probe
    min_samples_per_class: int = 8


_TASKS: dict[str, BenchTask] = {}


def register_task(task: BenchTask) -> BenchTask:
    if task.id in _TASKS:
        raise ValueError(f"Benchmark task '{task.id}' is already registered.")
    _TASKS[task.id] = task
    return task


def get_task(task_id: str) -> BenchTask:
    try:
        return _TASKS[task_id]
    except KeyError:
        raise KeyError(
            f"Unknown benchmark task '{task_id}'. "
            f"Available: {', '.join(sorted(_TASKS)) or '(none registered)'}"
        ) from None


def list_tasks(modality: str | None = None) -> list[BenchTask]:
    tasks = sorted(_TASKS.values(), key=lambda t: t.id)
    if modality:
        tasks = [t for t in tasks if t.modality == modality]
    return tasks


def _load_all() -> None:
    """Import task modules so the registry is populated."""
    from obrian.benchmark import (  # noqa: F401
        tasks_eeg,
        tasks_fmri,
        tasks_fnirs,
        tasks_ieeg,
        tasks_meg,
    )


def ensure_tasks() -> None:
    if not _TASKS:
        _load_all()


@dataclass
class TaskData:
    """Loaded task: samples plus resolved class names."""

    task: BenchTask
    samples: list[BenchSample] = field(default_factory=list)
    class_names: list[str] = field(default_factory=list)
