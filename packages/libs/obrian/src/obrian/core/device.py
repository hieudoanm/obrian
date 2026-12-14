"""Compute device detection.

Priority: CUDA > MPS > CPU. torch is an optional dependency — when it is not
installed we can only report CPU.
"""

from __future__ import annotations

from dataclasses import dataclass

from obrian.core.exceptions import DeviceError


@dataclass
class DeviceInfo:
    requested: str
    resolved: str
    available: list[str]
    backend: str  # "torch" or "none"


def _torch_devices() -> list[str]:
    try:
        import torch
    except ImportError:
        return []
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.insert(0, "cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        devices.insert(0, "mps")
    return devices


def _cuda_device_count() -> int:
    try:
        import torch
    except ImportError:
        return 0
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.device_count()


def detect_device(preferred: str = "auto") -> DeviceInfo:
    """Resolve a device request to a concrete device string.

    ``auto`` picks the fastest verified backend (CUDA > MPS > CPU).
    ``cuda`` or ``cuda:N`` is accepted when CUDA is available; an
    out-of-range index raises instead of silently falling back.
    """
    available = _torch_devices() or ["cpu"]
    if preferred == "auto":
        resolved = available[0]
    elif preferred.startswith("cuda"):
        if "cuda" not in available:
            raise DeviceError(
                f"Device '{preferred}' is not available. Available: {', '.join(available)}"
            )
        if ":" in preferred:
            try:
                idx = int(preferred.split(":", 1)[1])
            except ValueError:
                raise DeviceError(f"Invalid CUDA device '{preferred}'.") from None
            if idx >= _cuda_device_count():
                raise DeviceError(
                    f"CUDA device '{preferred}' is out of range "
                    f"({_cuda_device_count()} device(s) visible)."
                )
            resolved = preferred
        else:
            resolved = "cuda"
    elif preferred in available:
        resolved = preferred
    else:
        raise DeviceError(
            f"Device '{preferred}' is not available. Available: {', '.join(available)}"
        )
    backend = "torch" if _torch_installed() else "none"
    return DeviceInfo(requested=preferred, resolved=resolved, available=available, backend=backend)


def _torch_installed() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True
