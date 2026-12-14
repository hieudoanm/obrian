"""Installed-model lifecycle: pull, list, show, inspect, rm, ps state."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from obrian.core.config import Config
from obrian.core.downloader import download_model
from obrian.core.exceptions import (
    AlreadyInstalledError,
    DownloadError,
    IntegrityError,
    ModelNotFoundError,
    ModelNotInstalledError,
)
from obrian.core.registry import Registry
from obrian.models.manifest import ModelManifest


@dataclass
class InstalledModel:
    manifest: ModelManifest
    path: Path
    size_bytes: int

    @property
    def installed(self) -> bool:
        return self.path.is_dir()


class ModelManager:
    def __init__(self, config: Config | None = None, registry: Registry | None = None) -> None:
        self.config = config or Config()
        self.registry = registry or Registry()
        self.config.ensure_dirs()

    # -- paths ---------------------------------------------------------

    def model_dir(self, model_id: str) -> Path:
        return self.config.models_dir / model_id

    # -- queries --------------------------------------------------------

    def list_installed(self) -> list[InstalledModel]:
        out = []
        if not self.config.models_dir.is_dir():
            return out
        for manifest in self.registry.list():
            path = self.model_dir(manifest.id)
            if path.is_dir():
                out.append(InstalledModel(manifest, path, _dir_size(path)))
        return out

    def is_installed(self, model_id: str) -> bool:
        return self.model_dir(model_id).is_dir()

    def get_manifest(self, model_id: str, installed_only: bool = False) -> ModelManifest:
        manifest = self.registry.get(model_id)
        if installed_only and not self.is_installed(model_id):
            raise ModelNotInstalledError(
                f"Model '{model_id}' is not installed. Run: obrian pull {model_id}"
            )
        return manifest

    # -- lifecycle ------------------------------------------------------

    def pull(self, model_id: str) -> InstalledModel:
        """Download a model atomically: build in a temp dir, rename on success.

        A failed download leaves no trace in the model store, so `obrian pull`
        can simply be retried. Concurrent pulls of the same model are
        serialised by a lock file; a pull of an already-installed model is
        rejected inside the lock so a racer cannot clobber a good install.
        """
        manifest = self.registry.get(model_id)
        path = self.model_dir(model_id)
        self.config.ensure_dirs()
        with _pull_lock(self.config.models_dir, model_id):
            if path.is_dir() and any(path.iterdir()):
                raise AlreadyInstalledError(f"Model '{model_id}' is already installed.")

            tmp = Path(tempfile.mkdtemp(prefix=f".{model_id}.tmp-", dir=self.config.models_dir))
            try:
                (tmp / "manifest.yaml").write_text(manifest.to_yaml())
                download_model(manifest, tmp)
                self._verify_artifacts(manifest, tmp)
                revisions = _artifact_revisions(tmp)
                (tmp / "metadata.json").write_text(
                    json.dumps(
                        {
                            "id": manifest.id,
                            "version": manifest.version,
                            "license": manifest.license.model_dump(),
                            "pulled_at": datetime.now(UTC).isoformat(),
                            "checkpoint_sha256": checkpoint_hashes(tmp),
                            "artifact_revisions": revisions,
                            "integrity": _integrity_status(revisions),
                        },
                        indent=2,
                    )
                )
                if path.exists():
                    path.rmdir()  # pre-existing empty dir from an older version
                tmp.rename(path)
            except Exception:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
        return InstalledModel(manifest, path, _dir_size(path))

    @staticmethod
    def _verify_artifacts(manifest: ModelManifest, model_dir: Path) -> None:
        """Every declared artifact must contain real files, not just a dir.

        When the manifest names a checkpoint ``filename`` it must exist and
        be non-empty; otherwise at least one non-empty file is required.
        """
        for artifact in manifest.artifacts:
            art_dir = model_dir / "checkpoints" / artifact.name
            files = [f for f in art_dir.rglob("*") if f.is_file()] if art_dir.is_dir() else []
            if not files or not any(f.stat().st_size > 0 for f in files):
                raise IntegrityError(
                    f"Artifact '{artifact.name}' of model '{manifest.id}' "
                    "downloaded empty or is missing."
                )
            if artifact.filename:
                expected = artifact.filename.replace("\\", "/")
                nested = [
                    f
                    for f in files
                    if f.relative_to(art_dir).as_posix() == expected
                    or ("/" not in expected and f.name == expected)
                ]
                if not nested or not any(f.stat().st_size > 0 for f in nested):
                    raise IntegrityError(
                        f"Artifact '{artifact.name}' of model '{manifest.id}' is "
                        f"missing required file '{artifact.filename}'."
                    )

    def remove(self, model_id: str) -> None:
        path = self.model_dir(model_id)
        self.registry.get(model_id)  # validates the id exists
        if not path.is_dir():
            raise ModelNotFoundError(f"Model '{model_id}' is not installed.")
        shutil.rmtree(path)

    # -- provenance -------------------------------------------------------

    def install_metadata(self, model_id: str) -> dict:
        """Pull-time metadata.json contents, or {} when absent/corrupt."""
        meta = self.model_dir(model_id) / "metadata.json"
        if not meta.is_file():
            return {}
        try:
            data = json.loads(meta.read_text())
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}

    def checkpoint_hashes(self, model_id: str) -> dict[str, str]:
        """SHA-256 of installed checkpoint files, recorded at pull time."""
        hashes = self.install_metadata(model_id).get("checkpoint_sha256", {})
        return hashes if isinstance(hashes, dict) else {}

    def artifact_revisions(self, model_id: str) -> dict[str, str | None]:
        """Resolved upstream revision per artifact, recorded at pull time."""
        revs = self.install_metadata(model_id).get("artifact_revisions", {})
        return revs if isinstance(revs, dict) else {}

    # -- loaded-state (ps) ----------------------------------------------
    # Entries are keyed by (pid, model): each process owns only its own
    # records, so `obrian serve` and concurrent `obrian run`s cannot erase each
    # other's state. Writes are locked + atomic (tmp file + os.replace).

    def loaded_models(self) -> list[dict]:
        """All recorded loads, including entries left by dead processes."""
        if not self.config.state_file.is_file():
            return []
        try:
            return json.loads(self.config.state_file.read_text()).get("loaded", [])
        except json.JSONDecodeError:
            return []

    def alive_loaded_models(self) -> list[dict]:
        """Loaded entries whose owning process is still running.

        The state file is diagnostic only — a crashed `obrian serve` or exited
        `obrian run` must not leave phantom 'loaded' entries behind.
        """
        return [m for m in self.loaded_models() if _pid_alive(m.get("pid"))]

    def mark_loaded(self, model_id: str, device: str) -> None:
        from obrian import __version__

        with _state_lock(self.config):
            loaded = _live_entries(self.loaded_models())
            loaded = [
                m
                for m in loaded
                if not (m.get("model") == model_id and m.get("pid") == os.getpid())
            ]
            loaded.append(
                {
                    "model": model_id,
                    "device": device,
                    "pid": os.getpid(),
                    "loaded_at": datetime.now(UTC).isoformat(),
                    "runtime_version": __version__,
                }
            )
            _write_state(self.config, loaded)

    def mark_unloaded(self, model_id: str) -> None:
        """Remove only THIS process's record for the model."""
        with _state_lock(self.config):
            _write_state(
                self.config,
                [
                    m
                    for m in _live_entries(self.loaded_models())
                    if not (m.get("model") == model_id and m.get("pid") == os.getpid())
                ],
            )


try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None


@contextmanager
def _state_lock(config: Config):
    """Serialise read-modify-write cycles on the state file across processes."""
    config.ensure_dirs()
    lock_path = config.state_file.with_suffix(".lock")
    if fcntl is None:
        yield
        return
    with lock_path.open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _live_entries(loaded: list[dict]) -> list[dict]:
    """Drop records owned by dead processes (also prunes legacy pid-less rows)."""
    return [m for m in loaded if _pid_alive(m.get("pid"))]


def _write_state(config: Config, loaded: list[dict]) -> None:
    """Atomic state write: tmp file in the same dir + os.replace."""
    config.ensure_dirs()
    tmp = config.state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps({"loaded": loaded}, indent=2))
    os.replace(tmp, config.state_file)


_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def _integrity_status(revisions: dict[str, str | None]) -> dict:
    """Honest integrity label: local fingerprints are NOT upstream-verified.

    ``local_fingerprint_recorded`` means we hashed the files after download;
    no authoritative upstream digest was checked. ``revision_pinned`` is true
    only when every artifact resolved to an immutable 40-hex commit SHA.
    """
    pinned = bool(revisions) and all(
        isinstance(r, str) and _COMMIT_SHA_RE.match(r) for r in revisions.values()
    )
    return {
        "status": "local_fingerprint_recorded",
        "algorithm": "sha256",
        "scope": "local checkpoint files hashed at pull time; no upstream checksum was verified",
        "revision_pinned": pinned,
    }


def _artifact_revisions(model_dir: Path) -> dict[str, str | None]:
    """Resolved upstream revision per artifact, from pull-time metadata."""
    out: dict[str, str | None] = {}
    ckpt = model_dir / "checkpoints"
    if not ckpt.is_dir():
        return out
    for meta_file in sorted(ckpt.glob("*/*.artifact.json")):
        try:
            meta = json.loads(meta_file.read_text())
        except json.JSONDecodeError:
            continue
        out[meta.get("name", meta_file.stem.removesuffix(".artifact"))] = meta.get(
            "resolved_revision"
        )
    return out


@contextmanager
def _pull_lock(models_dir: Path, model_id: str):
    """Per-model pull lock: an O_EXCL lockfile serialises concurrent pulls.

    A lock whose recorded pid is dead is reclaimed; a live lock is waited on
    briefly, then the pull fails fast rather than downloading twice.
    """
    lock = models_dir / f".{model_id}.lock"
    deadline = time.monotonic() + 300
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                holder = int(lock.read_text().strip() or "0")
            except (ValueError, OSError):
                holder = 0
            if holder and not _pid_alive(holder):
                lock.unlink(missing_ok=True)
                continue
            if time.monotonic() > deadline:
                raise DownloadError(
                    f"Another pull of '{model_id}' is in progress; try again later."
                ) from None
            time.sleep(0.5)
            continue
        try:
            os.write(fd, str(os.getpid()).encode())
        finally:
            os.close(fd)
        try:
            yield
        finally:
            lock.unlink(missing_ok=True)
        return


def _pid_alive(pid: int | None) -> bool:
    if pid is None:
        return False  # legacy entries without a pid are treated as stale
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".h5"}


def checkpoint_hashes(model_dir: Path) -> dict[str, str]:
    """SHA-256 of weight files under checkpoints/. Called once at pull time."""
    import hashlib

    ckpt = model_dir / "checkpoints"
    if not ckpt.is_dir():
        return {}
    hashes = {}
    for f in sorted(ckpt.rglob("*")):
        if f.is_file() and f.suffix in _WEIGHT_SUFFIXES and ".cache" not in f.parts:
            h = hashlib.sha256()
            with f.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            hashes[str(f.relative_to(ckpt))] = h.hexdigest()
    return hashes
