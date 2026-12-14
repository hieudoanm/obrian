"""Manifest → QML card/detail dict builders for the Models page."""

from __future__ import annotations

from typing import Any

MODALITIES = ["eeg", "meg", "ieeg", "fnirs", "fmri"]

BADGE = {
    "installed": ("Installed", "success"),
    "loading": ("Loading…", "accent"),
    "loaded": ("Loaded", "accent"),
    "available": ("Available", "neutral"),
}


def _params_of(m: Any) -> float:
    arch = getattr(m, "architecture", None) or {}
    best = -1.0
    for key, value in arch.items():
        if "param" not in str(key).lower():
            continue
        try:
            best = max(best, float(str(value).replace("_", "")))
        except (TypeError, ValueError):
            continue
    return best


def _fmt_params(n: float) -> str:
    if n < 0:
        return ""
    if n >= 1e9:
        return f"{n / 1e9:.1f}B"
    if n >= 1e6:
        return f"{n / 1e6:.0f}M"
    if n >= 1e3:
        return f"{n / 1e3:.0f}K"
    return f"{n:.0f}"


def _verified_summary(m: Any) -> str:
    verification = getattr(m, "verification", None) or {}
    parts = []
    for modality, v in verification.items():
        if not getattr(v, "inference_verified", False):
            continue
        devices = ", ".join(getattr(v, "hardware_verified", []) or []) or "device unknown"
        parts.append(f"{modality} ({devices})")
    return "Inference-verified: " + (", ".join(parts) if parts else "none yet")


def _manifest_card(m: Any, state: str) -> dict[str, Any]:
    text, kind = BADGE[state]
    sub = " · ".join(x for x in (m.provider, m.status or "experimental") if x)
    caps = ", ".join(m.capabilities or [])
    params = _fmt_params(_params_of(m))
    return {
        "id": m.id,
        "name": m.name or m.id,
        "sub": sub,
        "modalities": ", ".join(m.modalities).upper(),
        "verified": _verified_summary(m),
        "footer": " · ".join(b for b in (caps, f"{params} params" if params else "") if b),
        "badgeText": text,
        "badgeKind": kind,
    }


def detail_map(ctx: Any, m: Any, busy_label: str) -> dict[str, Any]:
    """Full detail dict for the currently-open manifest."""
    installed = ctx.sdk.is_installed(m.id)
    loaded = m.id in ctx.sdk.loaded_ids()
    state = "loaded" if loaded else "installed" if installed else "available"
    badge_text, badge_kind = BADGE[state]

    inp_rows: list[str] = []
    inp = m.input
    if inp is not None:
        if inp.representation:
            inp_rows.append(f"Representation: {inp.representation}")
        if inp.sampling_rate_hz:
            inp_rows.append(f"Sampling rate: {inp.sampling_rate_hz} Hz")
        if inp.units:
            inp_rows.append(f"Units: {inp.units}")
        if inp.channels:
            inp_rows.append("Channels: " + ", ".join(f"{k}={v}" for k, v in inp.channels.items()))
        if inp.window:
            inp_rows.append("Window: " + ", ".join(f"{k}={v}" for k, v in inp.window.items()))

    src = m.source or {}
    repo = src.get("repository") or src.get("repo") or src.get("url")
    caps = m.capabilities or []
    return {
        "id": m.id,
        "name": m.name or m.id,
        "description": m.description or "",
        "badgeText": badge_text,
        "badgeKind": badge_kind,
        "installed": installed,
        "loaded": loaded,
        "capabilities": ", ".join(caps) if caps else "—",
        "modalities": ", ".join(m.modalities) or "—",
        "publishedModalities": (
            ", ".join(m.published_modalities)
            if m.published_modalities and set(m.published_modalities) != set(m.modalities)
            else ""
        ),
        "devices": ", ".join(m.supported_devices),
        "inputRows": inp_rows
        or (["Declared but empty"] if inp is not None else ["Not declared in manifest."]),
        "provider": m.provider or "—",
        "repository": repo or "—",
        "license": f"code: {m.license.code}, weights: {m.license.weights}",
        "statusLabel": busy_label,
        "installEnabled": not busy_label and not installed,
        "loadEnabled": installed and not busy_label,
        "loadText": "Unload" if loaded else "Load",
        "removeEnabled": installed and not busy_label,
        "installText": "Installed" if installed else "Install",
    }


EMPTY_DETAIL: dict[str, Any] = {
    "id": "",
    "name": "",
    "description": "",
    "badgeText": "",
    "badgeKind": "neutral",
    "installed": False,
    "loaded": False,
    "capabilities": "",
    "modalities": "",
    "publishedModalities": "",
    "devices": "",
    "inputRows": [],
    "provider": "",
    "repository": "",
    "license": "",
    "statusLabel": "",
    "installEnabled": False,
    "loadEnabled": False,
    "loadText": "Load",
    "removeEnabled": False,
    "installText": "Install",
}
