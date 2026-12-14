"""PyTorch port of the Brain-Harmony (BrainHarmonix) fMRI encoder.

NeurIPS 2025 — "Brain-Harmony: A Multimodal Foundation Model for fMRI"
(hzlab/Brain-Harmony). Inference contract reproduced from the upstream
Python repository and the benchmark-validated Rust port
(eugenehp/brainharmony-rs). Weights: huggingface.co/eugenehp/BrainHarmony
(HF metadata MIT; project badge CC BY-NC-SA 4.0 — see vendor/NOTICE).
"""

from obrian.vendor.brainharmony.model import (
    build_encoder,
    load_encoder_weights,
    load_geoh_csv,
    load_gradient_csv,
)

__all__ = ["build_encoder", "load_encoder_weights", "load_geoh_csv", "load_gradient_csv"]
