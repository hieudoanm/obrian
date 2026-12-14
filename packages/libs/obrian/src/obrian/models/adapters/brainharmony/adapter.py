"""BrainHarmony adapter (Brain-Harmony / BrainHarmonix, NeurIPS 2025).

Brain-Harmony is a ViT-Base JEPA foundation model for Schaefer-400
parcellated fMRI, pretrained on large-scale resting-state data. The encoder
embeds non-overlapping 48-timepoint patches per ROI with a linear
projection, adds purely spatial positional embeddings — a sincos table over
the ROI index concatenated with a learned projection of the ROI's
brain-gradient (30-d) and geometric-harmonics (200-d) descriptors — and
runs 12 pre-norm transformer blocks (768-d, 12 heads). The implementation
is a clean PyTorch port in ``obrian/vendor/brainharmony/`` reproducing the
inference contract of hzlab/Brain-Harmony and the benchmark-validated Rust
port eugenehp/brainharmony-rs; only the encoder is ported (the JEPA
predictor is pretraining machinery).

Input contract:
  - parcellated BOLD series in the Schaefer-400 atlas, exactly
    ``(400, n_times)`` with ``n_times`` a multiple of 48 (the patch size);
    upstream pretraining used 864 timepoints (18 patches, 7200 tokens) but
    the architecture is length-flexible — the sincos/gradient positional
    embeddings depend only on the ROI index;
  - per-ROI z-score over time (upstream ``preprocess="zscore"``), applied
    inside the adapter and recorded in provenance. Upstream optionally
    applies a second dataset-level robust scaling with statistics computed
    over the training corpus; those statistics do not ship with the
    weights, so this adapter does not apply it.

Output: mean-pooled 768-d embedding, plus the structured token tensor
``(n_patches, 768)`` with ``n_patches = 400 * n_times // 48`` in ROI-major
order (upstream's native output layout).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from obrian.core.exceptions import (
    ModelDependencyError,
    NotLoadedError,
    ValidationError,
)
from obrian.core.preprocessing import (
    ChannelSelection,
    PreprocessingRecord,
    Scaling,
    Windowing,
)
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.base import BaseModelAdapter

_N_ROIS = 400
_PATCH = 48
_EMBED_DIM = 768


class BrainHarmonyAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"
        self._gradient = None
        self._geoh = None

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import safetensors  # noqa: F401 — weight format
            import torch

            from obrian.vendor.brainharmony.model import (
                build_encoder,
                load_encoder_weights,
                load_geoh_csv,
                load_gradient_csv,
            )
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, numpy and safetensors. "
                f"{install_hint('brainharmony')}"
            ) from e
        from obrian.core.device import detect_device

        self._device = detect_device(device).resolved
        ckpt_path = self._find_file("harmonix-f.safetensors")
        grad_path = self._find_file("gradient_mapping_400.csv")
        geoh_path = self._find_file("schaefer400_roi_eigenmodes.csv")

        model = build_encoder(torch)
        load_encoder_weights(model, ckpt_path, torch)
        model.to(self._device).eval()
        self._gradient = torch.from_numpy(load_gradient_csv(grad_path)).to(self._device)
        self._geoh = torch.from_numpy(load_geoh_csv(geoh_path)).to(self._device)
        self._model = model
        self._torch = torch

    def unload(self) -> None:
        self._model = None
        self._torch = None
        self._gradient = None
        self._geoh = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "fmri":
            raise ValidationError(f"'{self.manifest.id}' supports fmri only, got '{modality}'.")
        arr = self._as_array(data)
        if arr.ndim != 2:
            raise ValidationError(
                f"BrainHarmony expects a (400, n_times) Schaefer-400 parcellated BOLD "
                f"array, got shape {arr.shape}."
            )
        if arr.shape[0] != _N_ROIS:
            raise ValidationError(
                f"'{self.manifest.id}' requires exactly {_N_ROIS} Schaefer ROIs, "
                f"got {arr.shape[0]}."
            )
        if arr.shape[1] % _PATCH != 0:
            raise ValidationError(
                f"'{self.manifest.id}' requires n_times to be a multiple of {_PATCH} "
                f"(the patch size), got {arr.shape[1]}."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch

        arr = self._as_array(data).astype(np.float32)  # (400, n_times)
        n_times = arr.shape[1]

        # per-ROI z-score over time (upstream preprocess="zscore")
        x = (arr - arr.mean(axis=1, keepdims=True)) / (arr.std(axis=1, keepdims=True) + 1e-9)
        xt = torch.from_numpy(x[None, None]).to(self._device)  # (1, 1, 400, T)

        preprocessing = PreprocessingRecord(
            scaling=Scaling(method="zscore", scope="per_channel"),
            normalization=(
                "per-ROI z-score over time (upstream preprocess='zscore'); upstream's "
                "optional dataset-level robust scaling is not applied — its statistics "
                "do not ship with the released weights"
            ),
            channels=ChannelSelection(
                names=[f"Schaefer-400 ROI {i + 1}" for i in range(_N_ROIS)],
                count=_N_ROIS,
                mode="all",
            ),
            windowing=Windowing(
                window_samples=n_times,
                input_samples=n_times,
                n_windows=1,
                discarded_samples=0,
                incomplete="drop",
                duration_s=None,
            ),
            geometry="input must already be parcellated in the Schaefer-400 atlas",
            notes=[
                f"non-overlapping {_PATCH}-timepoint patches per ROI, linear patch embed",
                "positional embedding is purely spatial: sincos over ROI index + learned "
                "brain-gradient/geometric-harmonics projections, shared across time patches",
                "embedding = mean over all ROI x time-patch tokens; 'tokens' key exposes "
                "the native ROI-major (400*n_patches, 768) token tensor",
            ],
        ).to_dict()

        with torch.no_grad():
            tokens = model(xt, self._gradient, self._geoh)  # (1, n_tokens, 768)
        tokens = tokens[0].float()  # (n_tokens, 768)
        emb = tokens.mean(dim=0, keepdim=True)  # (1, 768)
        return {
            "embeddings": emb,
            "tokens": tokens,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": str(next(model.parameters()).device),
            "preprocessing": preprocessing,
        }

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "n_rois": _N_ROIS,
            "patch_size": _PATCH,
            "embed_dim": _EMBED_DIM,
            "upstream": "hzlab/Brain-Harmony (NeurIPS 2025)",
        }

    # -- helpers ----------------------------------------------------------------

    def _find_file(self, name: str) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(name))
            if hits:
                return hits[0]
        raise NotLoadedError(
            f"BrainHarmony artifact '{name}' not found under {self._model_dir}. "
            f"Run `obrian pull {self.manifest.id}` first."
        )

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    @staticmethod
    def _as_array(data: BrainRecording) -> np.ndarray:
        d = data.data
        if data.source_path is not None or isinstance(d, (str, Path)):
            path = data.source_path or Path(d)
            if path.suffix == ".npz":
                z = np.load(path)
                key = list(z.keys())[0]
                return np.asarray(z[key], dtype=np.float32)
            if path.suffix == ".npy":
                return np.asarray(np.load(path), dtype=np.float32)
            raise ValidationError(
                f"BrainHarmony reads parcellated series from .npy/.npz or arrays, got '{path}'."
            )
        return np.asarray(d, dtype=np.float32)
