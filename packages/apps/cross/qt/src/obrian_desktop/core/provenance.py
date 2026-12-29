"""Provenance contract — every derived artifact records its origin.

A provenance record answers: what was the source, what transformation ran,
with which parameters, using which software versions, when, and with which
warnings. It is embedded in sidecar metadata (``.npy.json``) and recording
``metadata["provenance"]`` so derived data stays traceable across restarts.

Contract (schema v1)::

    {
      "schema": 1,
      "created_at": <unix ts>,
      "source":  {"path": str, "kind": str},
      "output":  {"path": str, "format": str},
      "method":  str,            # e.g. "obrian-desktop workbench"
      "params":  {...},          # op parameters, verbatim
      "software": {"obrian_desktop": str, "numpy": str, ...},
      "warnings": [str, ...],
    }
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
_APP_VERSION = "0.0.1"


def tool_versions() -> dict[str, str]:
    """Versions of the libraries that can appear in a derivation chain."""
    out: dict[str, str] = {"obrian_desktop": _APP_VERSION}
    for mod in ("numpy", "scipy", "mne", "nibabel"):
        try:
            m = __import__(mod)
            out[mod] = str(getattr(m, "__version__", "?"))
        except Exception:
            continue
    return out


def build_provenance(
    source_path: str | Path | None,
    output_path: str | Path | None,
    output_format: str,
    method: str,
    params: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    source_kind: str = "",
) -> dict[str, Any]:
    """Assemble a provenance record (schema v1). Missing fields are recorded
    as empty strings rather than dropped."""
    return {
        "schema": SCHEMA_VERSION,
        "created_at": time.time(),
        "source": {"path": str(source_path) if source_path else "", "kind": source_kind},
        "output": {"path": str(output_path) if output_path else "", "format": output_format},
        "method": method,
        "params": params or {},
        "software": tool_versions(),
        "warnings": list(warnings or []),
    }


def merge_metadata(base: dict[str, Any] | None, derived: dict[str, Any]) -> dict[str, Any]:
    """Merge derived metadata without silently discarding acquisition fields.

    Original keys are preserved verbatim; new keys land at top level unless
    they are provenance bookkeeping. Existing ``provenance`` chains are kept
    as a list so multi-step pipelines stay auditable.
    """
    out = dict(base or {})
    prov = derived.get("provenance")
    if prov:
        existing = out.get("provenance")
        chain = list(existing) if isinstance(existing, list) else ([existing] if existing else [])
        chain.append(prov)
        out["provenance"] = chain
    for k, v in derived.items():
        if k != "provenance":
            out[k] = v
    return out
