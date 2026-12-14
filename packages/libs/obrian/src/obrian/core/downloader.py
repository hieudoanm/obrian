"""Checkpoint downloading via Hugging Face Hub.

`huggingface_hub` is an optional dependency (the ``hf`` extra).

Every artifact records the *resolved* upstream revision: when the manifest
does not pin one, the current `main` commit SHA is resolved at pull time and
persisted, so a later upstream push cannot silently change what was
downloaded.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from obrian.core.exceptions import DownloadError, ModelDependencyError
from obrian.models.manifest import Artifact, ModelManifest


def _require_hub():
    from obrian.core.release import install_hint

    try:
        from huggingface_hub import model_info, snapshot_download
    except ImportError as e:
        raise ModelDependencyError(
            f"Downloading models requires the 'hf' extra. {install_hint('hf')}"
        ) from e
    return snapshot_download, model_info


def resolve_revision(repository: str, revision: str | None) -> str | None:
    """Pin to an immutable commit SHA when the manifest leaves revision open."""
    if revision:
        return revision
    _, model_info = _require_hub()
    try:
        return model_info(repository).sha
    except Exception:
        # Resolution is best-effort: snapshot_download still works on `main`,
        # we just cannot prove which commit was fetched.
        return None


def _download_url(artifact: Artifact, dest_dir: Path) -> Path:
    """Fetch a single-file artifact over plain HTTP(S) into dest_dir."""
    import urllib.parse
    import urllib.request

    url = artifact.repository or ""
    if not url.startswith(("https://", "http://")):
        raise DownloadError(f"Artifact '{artifact.name}' has source 'url' but no http(s) URL.")
    filename = artifact.filename or Path(urllib.parse.urlparse(url).path).name
    if not filename:
        raise DownloadError(f"Artifact '{artifact.name}' URL has no filename.")
    dest = dest_dir / filename
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, open(dest, "wb") as fh:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
    except Exception as e:
        raise DownloadError(f"Failed to download {url}: {e}") from e
    return dest_dir


def download_artifact(artifact: Artifact, dest_dir: Path) -> Path:
    """Download one artifact into dest_dir. Returns the local path."""
    if artifact.source == "url":
        path = _download_url(artifact, dest_dir)
        _write_artifact_meta(dest_dir, artifact, path, artifact.revision)
        return path
    if artifact.source != "huggingface" or not artifact.repository:
        raise DownloadError(
            f"Artifact '{artifact.name}' has unsupported source "
            f"'{artifact.source}'. Only Hugging Face and 'url' artifacts "
            "are supported."
        )
    snapshot_download, _ = _require_hub()
    revision = resolve_revision(artifact.repository, artifact.revision)
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        path = Path(
            snapshot_download(
                repo_id=artifact.repository,
                revision=revision,
                local_dir=str(dest_dir),
                allow_patterns=([artifact.filename, "config.json"] if artifact.filename else None),
            )
        )
    except Exception as e:
        raise DownloadError(f"Failed to download {artifact.repository}: {e}") from e
    _write_artifact_meta(dest_dir, artifact, path, revision)
    return path


def _write_artifact_meta(
    dest_dir: Path, artifact: Artifact, path: Path, resolved_revision: str | None
) -> None:
    meta = {
        "name": artifact.name,
        "source": artifact.source,
        "repository": artifact.repository,
        "requested_revision": artifact.revision,
        "resolved_revision": resolved_revision,
        "local_path": str(path),
        "downloaded_at": datetime.now(UTC).isoformat(),
        "files": [
            {"name": str(p.relative_to(path)), "size_bytes": p.stat().st_size}
            for p in sorted(path.rglob("*"))
            if p.is_file()
        ],
    }
    (dest_dir / f"{artifact.name}.artifact.json").write_text(json.dumps(meta, indent=2))


def download_model(manifest: ModelManifest, model_dir: Path) -> list[Path]:
    """Download all artifacts of a manifest into model_dir/checkpoints."""
    ckpt_dir = model_dir / "checkpoints"
    paths = []
    for artifact in manifest.artifacts:
        paths.append(download_artifact(artifact, ckpt_dir / artifact.name))
    return paths
